use crate::expressions::common::downcast_int64;
use datafusion::arrow::array::{ArrayRef, Int64Array};
use datafusion::arrow::datatypes::{DataType, Int64Type};
use datafusion::common::DataFusionError;
use datafusion::error::Result;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use std::sync::Arc;

/// SplitMix64 finalizer (Steele, Lea, Flood, 2014) with the golden-gamma
/// increment. Every step (wrapping add, xor-shift, multiplication by an odd
/// constant) is invertible modulo 2^64, so the whole map is a permutation of
/// the 64-bit values.
#[inline]
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Seeded 64-bit mixer: `splitmix64(splitmix64(x) ^ seed)`.
///
/// For a fixed `seed` it is a bijection on `i64` (a composition of
/// bijections), so distinct inputs always give distinct outputs. The seed is
/// applied in the mixed domain, so different seeds do not just shift the
/// input sequence.
#[inline]
pub(crate) fn mix64(x: i64, seed: i64) -> i64 {
    splitmix64(splitmix64(x as u64) ^ (seed as u64)) as i64
}

/// DataFusion scalar UDF applying [`mix64`] with a fixed seed to an `Int64`
/// column. Nulls stay nulls.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct Mix64 {
    signature: Signature,
    seed: i64,
}

impl Mix64 {
    pub(crate) fn new(seed: i64) -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
            seed,
        }
    }
}

impl ScalarUDFImpl for Mix64 {
    fn name(&self) -> &str {
        "mix64"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        if arg_types != [DataType::Int64] {
            return Err(DataFusionError::Plan(format!(
                "mix64 expects exactly one Int64 argument, got: {arg_types:?}"
            )));
        }
        Ok(DataType::Int64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        if arrays.len() != 1 {
            return Err(DataFusionError::Plan(format!(
                "mix64 expects exactly one argument, got: {}",
                arrays.len()
            )));
        }
        let x = downcast_int64(&arrays[0], "mix64", "first")?;
        let seed = self.seed;
        let result: Int64Array = x.unary::<_, Int64Type>(|v| mix64(v, seed));
        Ok(ColumnarValue::Array(Arc::new(result) as ArrayRef))
    }
}

/// Builds an [`Expr`] that applies [`mix64`] with the given `seed` to an
/// `Int64` expression.
pub(crate) fn mix64_expr(x: Expr, seed: i64) -> Expr {
    ScalarUDF::from(Mix64::new(seed)).call(vec![x])
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Array;
    use datafusion::prelude::*;
    use std::collections::HashSet;

    #[test]
    fn test_mix64_is_injective_on_a_range() {
        for seed in [0i64, 42, -1, i64::MIN] {
            let outs: HashSet<i64> = (-50_000i64..50_000).map(|x| mix64(x, seed)).collect();
            assert_eq!(outs.len(), 100_000, "collision for seed {seed}");
        }
    }

    #[test]
    fn test_mix64_depends_on_seed() {
        let same = (0i64..1000).filter(|&x| mix64(x, 1) == mix64(x, 2)).count();
        assert_eq!(same, 0);
    }

    #[test]
    fn test_mix64_sequential_ids_look_uniform() {
        // Rough sanity check: the order of mixed sequential ids is not the
        // order of the ids themselves (about half of the adjacent pairs swap).
        let n = 100_000i64;
        let inversions = (0..n - 1)
            .filter(|&x| mix64(x, 7) > mix64(x + 1, 7))
            .count() as f64;
        let frac = inversions / (n - 1) as f64;
        assert!(
            (0.48..0.52).contains(&frac),
            "fraction of inversions {frac}"
        );
    }

    #[tokio::test]
    async fn test_mix64_udf_matches_scalar_and_keeps_nulls() -> Result<()> {
        let ctx = SessionContext::new();
        let df = ctx.read_batch(datafusion::arrow::array::RecordBatch::try_from_iter(vec![
            (
                "x",
                Arc::new(Int64Array::from(vec![Some(1i64), None, Some(-7)])) as ArrayRef,
            ),
        ])?)?;
        let batches = df
            .select(vec![mix64_expr(col("x"), 99).alias("h")])?
            .collect()
            .await?;
        let h = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(h.value(0), mix64(1, 99));
        assert!(h.is_null(1));
        assert_eq!(h.value(2), mix64(-7, 99));
        Ok(())
    }
}

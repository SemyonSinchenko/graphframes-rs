//! Parquet encoding of checkpoints.
//!
//! Checkpoints are dominated by `Int64` vertex ids, which are written sorted (or at
//! least clustered) by key. `DELTA_BINARY_PACKED` stores them as bit-packed deltas,
//! which is much smaller than plain values and, unlike dictionary encoding, does not
//! build a per-row-group dictionary for high-cardinality ids. It only applies to
//! INT32/INT64 physical columns; every other column keeps the default encoding.

use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::config::{ParquetColumnOptions, TableParquetOptions};
use datafusion::parquet::basic::Encoding;
use datafusion::parquet::file::properties::WriterProperties;
use datafusion::parquet::schema::types::ColumnPath;
use datafusion::prelude::SessionContext;

/// Whether the Arrow type is stored with an INT32/INT64 parquet physical type.
fn is_integer_physical(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
    )
}

/// Top-level columns that are written with `DELTA_BINARY_PACKED`.
pub(crate) fn delta_columns(schema: &Schema) -> Vec<String> {
    schema
        .fields()
        .iter()
        .filter(|f| is_integer_physical(f.data_type()))
        .map(|f| f.name().clone())
        .collect()
}

/// Writer properties for `AsyncArrowWriter`-based checkpoints.
pub(crate) fn checkpoint_writer_properties(schema: &Schema) -> WriterProperties {
    delta_columns(schema)
        .into_iter()
        .fold(WriterProperties::builder(), |b, name| {
            let path = ColumnPath::new(vec![name]);
            // dictionary encoding takes precedence over the column encoding: disable it
            b.set_column_dictionary_enabled(path.clone(), false)
                .set_column_encoding(path, Encoding::DELTA_BINARY_PACKED)
        })
        .build()
}

/// Session parquet options plus `DELTA_BINARY_PACKED` for the integer columns, for
/// `DataFrame::write_parquet`-based checkpoints.
pub(crate) fn checkpoint_table_options(
    ctx: &SessionContext,
    schema: &Schema,
) -> TableParquetOptions {
    let mut options = ctx.state().default_table_options().parquet;
    for name in delta_columns(schema) {
        // column-specific options are addressed by a dotted path: a top-level name
        // containing a dot cannot be addressed unambiguously, keep its default
        if name.contains('.') {
            continue;
        }
        options.column_specific_options.insert(
            name,
            ParquetColumnOptions {
                encoding: Some("delta_binary_packed".to_string()),
                dictionary_enabled: Some(false),
                ..Default::default()
            },
        );
    }
    options
}

import os
import re

import pandas as pd


def nice_look_table(column_names: list, values: list):
    widths = [max(len(str(value[i])) for value in values + [column_names]) for i in range(len(column_names))]
    header = ''.join(f'{column.rjust(width)} ' for column, width in zip(column_names, widths))
    rows = []
    for value in values:
        row = ''.join(f'{str(v).rjust(width)} ' for v, width in zip(value, widths))
        rows.append(row)
    return header + '\n' + "\n".join(rows)


def _get_pandas_dtype_str(dtype) -> str:
    dtype_str = str(dtype)
    if dtype_str.startswith('int') or dtype_str.startswith('Int'):
        return dtype_str
    elif dtype_str.startswith('float') or dtype_str.startswith('Float'):
        return dtype_str
    elif dtype_str == 'bool':
        return 'bool'
    elif dtype_str == 'object':
        return 'object'
    elif dtype_str == 'datetime64[ns]':
        return 'datetime64[ns]'
    elif dtype_str == 'timedelta[ns]':
        return 'timedelta[ns]'
    elif dtype_str.startswith('datetime'):
        return dtype_str
    else:
        return dtype_str


def _get_column_descriptions(db_path: str) -> dict[str, dict[str, str]]:
    possible_paths = [
        os.path.join(db_path.rstrip('/\\'), 'database_description'),
        os.path.join(os.path.dirname(db_path.rstrip('/\\')), 'database_description'),
    ]
    if 'excel_database' in db_path:
        db_name = os.path.basename(db_path.rstrip('/\\'))
        dev_path = os.path.join(
            os.path.dirname(os.path.dirname(db_path.rstrip('/\\'))),
            'dev_databases', db_name, 'database_description'
        )
        possible_paths.append(dev_path)

    desc_dir = None
    for path in possible_paths:
        if os.path.isdir(path):
            desc_dir = path
            break
    if not desc_dir:
        return {}

    result: dict[str, dict[str, str]] = {}
    for filename in sorted(os.listdir(desc_dir)):
        if not filename.endswith('.csv'):
            continue
        file_path = os.path.join(desc_dir, filename)
        table_name = filename.replace('.csv', '')
        try:
            with open(file_path, encoding='utf-8') as file:
                file.readline()
                for line in file:
                    if ',' not in line:
                        continue
                    parts = line.split(',', 4)
                    if len(parts) < 3:
                        continue
                    column_name = parts[0].strip().strip('"')
                    column_description = parts[2].strip()
                    if column_name and column_description and len(column_description) >= 3 and not column_name.startswith('original_'):
                        result.setdefault(table_name, {})[column_name] = ' '.join(column_description.split())
        except Exception:
            continue
    return result


def _generate_foreign_key_comments(db_path: str) -> dict:
    possible_paths = [
        os.path.join(db_path.rstrip('/\\'), 'database_description'),
        os.path.join(os.path.dirname(db_path.rstrip('/\\')), 'database_description'),
    ]
    if 'excel_database' in db_path:
        db_name = os.path.basename(db_path.rstrip('/\\'))
        dev_path = os.path.join(
            os.path.dirname(os.path.dirname(db_path.rstrip('/\\'))),
            'dev_databases', db_name, 'database_description'
        )
        possible_paths.append(dev_path)

    desc_dir = None
    for path in possible_paths:
        if os.path.isdir(path):
            desc_dir = path
            break
    if not desc_dir:
        return {}

    table_columns: dict[str, set[str]] = {}
    for filename in sorted(os.listdir(desc_dir)):
        if not filename.endswith('.csv'):
            continue
        table_name = filename.replace('.csv', '')
        file_path = os.path.join(desc_dir, filename)
        try:
            with open(file_path, encoding='utf-8') as file:
                file.readline()
                columns = set()
                for line in file:
                    if ',' not in line:
                        continue
                    parts = line.split(',', 4)
                    if parts:
                        column_name = parts[0].strip().strip('"')
                        if column_name and not column_name.startswith('original_'):
                            columns.add(column_name)
                table_columns[table_name] = columns
        except Exception:
            continue

    column_tables: dict[str, list[str]] = {}
    for table, columns in table_columns.items():
        for column in columns:
            key = column.lower()
            if any(part in key for part in ['code', 'id', 'key', 'no']):
                column_tables.setdefault(column, []).append(table)

    relationship_lines: list[str] = []
    enum_lines: list[str] = []
    for filename in sorted(os.listdir(desc_dir)):
        if not filename.endswith('.csv'):
            continue
        file_path = os.path.join(desc_dir, filename)
        table_name = filename.replace('.csv', '')
        try:
            with open(file_path, encoding='utf-8') as file:
                file.readline()
                for line in file:
                    if ',' not in line:
                        continue
                    parts = line.split(',', 4)
                    if len(parts) < 4:
                        continue
                    column_name = parts[0].strip().strip('"')
                    column_description = parts[2].strip()
                    value_description = parts[4].strip().strip('"') if len(parts) > 4 else ""
                    if not column_name or column_name.startswith('original_'):
                        continue

                    foreign_key_match = re.search(r'[Rr]eferences?\s+the\s+`?(\w+)`?\s+table', column_description)
                    if foreign_key_match:
                        referenced_table = foreign_key_match.group(1)
                        relationship_lines.append(f"#   {table_name}.{column_name} relates to {referenced_table}.{column_name}")

                    if '|' in value_description:
                        enum_values = [value.strip() for value in value_description.split('|') if value.strip()]
                    elif '·' in value_description:
                        enum_values = re.split(r'·|[\\n]+', value_description)
                        enum_values = [value.strip() for value in enum_values if value.strip() and not value.startswith('commonsense')]
                    elif '\n' in value_description and len(value_description) > 20:
                        enum_values = [value.strip() for value in value_description.split('\n') if value.strip() and not value.startswith('commonsense')]
                    else:
                        enum_values = []
                    enum_values = [value for value in enum_values if 0 < len(value) <= 30 and not value.startswith('commonsense')]
                    if len(enum_values) >= 2:
                        sample = ', '.join(enum_values[:5])
                        suffix = " ..." if len(enum_values) > 5 else ""
                        enum_lines.append(f"#   Enum: `{table_name}`.`{column_name}` values: [{sample}{suffix}]")
        except Exception:
            continue

    inferred_relationships: set[str] = set()
    for column, tables in sorted(column_tables.items()):
        if len(tables) >= 2:
            for index in range(1, len(tables)):
                inferred_relationships.add(f"#   Related: `{tables[index]}`.{column} ↔ `{tables[0]}`.{column}")

    return {
        "rel_lines": relationship_lines + sorted(inferred_relationships),
        "enum_lines": enum_lines[:20],
    }


def generate_schema_prompt(db_path: str, num_rows: int | None = None) -> str:
    if not os.path.isdir(db_path):
        return f"# Database directory not found: {db_path}"

    full_dtypes = infer_full_dtype(db_path)
    blocks: list[str] = []
    csv_files = [filename for filename in sorted(os.listdir(db_path)) if filename.endswith(".csv")]

    for filename in csv_files:
        file_path = os.path.join(db_path, filename)
        try:
            df = pd.read_csv(file_path, nrows=3, low_memory=False)
        except Exception:
            continue
        table_name = os.path.splitext(filename)[0]
        columns = list(df.columns)
        column_descriptions = _get_column_descriptions(db_path).get(table_name, {})
        table_dtypes = full_dtypes.get(table_name, {})
        column_definitions = []
        for column in columns:
            dtype = table_dtypes.get(column, str(df[column].dtype))
            if column in column_descriptions:
                description = column_descriptions[column]
                column_definitions.append(f"    `{column}`: {dtype}  # {description}")
            else:
                column_definitions.append(f"    `{column}`: {dtype}")
        structure = f"# DataFrame: {table_name}\n{{\n" + ",\n".join(column_definitions) + "\n}"
        parts = [structure]
        if num_rows and num_rows > 0:
            try:
                sample_df = pd.read_csv(file_path, nrows=num_rows, low_memory=False)
                rows_prompt = nice_look_table(columns, sample_df.values.tolist())
                parts.append(f"/*\n {num_rows} example rows for {table_name}:\n{rows_prompt}\n */")
            except Exception:
                pass
        blocks.append("\n".join(parts))

    if not blocks:
        return f"# No CSV files found in: {db_path}"

    result = (
        "# NOTE: The following schema describes pandas DataFrame structure.\n"
        "# pandas DataFrame is the actual execution environment.\n\n"
        + "\n\n".join(blocks)
    )
    extra_information = _generate_foreign_key_comments(db_path)
    extra_parts = []
    if extra_information.get("rel_lines"):
        extra_parts.append("/* Table Relationships:\n" + "\n".join(extra_information["rel_lines"]) + "\n*/")
    if extra_information.get("enum_lines"):
        extra_parts.append("/* Enumerations:\n" + "\n".join(extra_information["enum_lines"]) + "\n*/")
    if extra_parts:
        result += "\n\n" + "\n\n".join(extra_parts)
    return result


def generate_csv_table_schema(csv_path: str) -> str:
    if not os.path.isdir(csv_path):
        return ""
    lines = []
    csv_files = [filename for filename in sorted(os.listdir(csv_path)) if filename.endswith(".csv")]
    for filename in csv_files:
        file_path = os.path.join(csv_path, filename)
        try:
            df = pd.read_csv(file_path, nrows=1)
        except Exception:
            continue
        table_name = os.path.splitext(filename)[0]
        columns = list(df.columns)
        lines.append(f"- Table: `{table_name}`")
        lines.append(f"  Columns: {', '.join(f'`{column}`' for column in columns)}")
    return "\n".join(lines)


def infer_full_dtype(csv_path: str) -> dict[str, dict[str, str]]:
    import warnings

    result: dict[str, dict[str, str]] = {}
    if not os.path.isdir(csv_path):
        return result
    csv_files = [filename for filename in sorted(os.listdir(csv_path)) if filename.endswith(".csv")]
    for filename in csv_files:
        file_path = os.path.join(csv_path, filename)
        table_name = os.path.splitext(filename)[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = pd.read_csv(file_path, low_memory=False)
        except Exception:
            continue
        result[table_name] = {column: str(df[column].dtype) for column in df.columns}
    return result

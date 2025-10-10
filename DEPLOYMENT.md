# Deployment Guide

## Production Deployment

### Prerequisites

- Rust 1.70+ (for building)
- SQLite 3.x (runtime)
- Target platform toolchain (for cross-compilation)

### Building for Production

#### Standard Release Build

```bash
# Build optimized release binary
cargo build --release

# Output: target/release/libmurkysql.dylib (macOS)
#         target/release/libmurkysql.so (Linux)
#         target/release/murkysql.dll (Windows)
```

#### Size-Optimized Build

```bash
# Build with size optimization
cargo build --profile release-small

# Further reduce size with strip
strip target/release-small/libmurkysql.*
```

#### Cross-Platform Builds

**iOS (ARM64)**
```bash
# Add target
rustup target add aarch64-apple-ios

# Build
cargo build --release --target aarch64-apple-ios

# Output: target/aarch64-apple-ios/release/libmurkysql.a
```

**Android (ARM64)**
```bash
# Install NDK and add target
rustup target add aarch64-linux-android

# Set NDK path
export ANDROID_NDK_HOME=/path/to/ndk

# Build
cargo build --release --target aarch64-linux-android

# Output: target/aarch64-linux-android/release/libmurkysql.so
```

**Linux (x86_64)**
```bash
rustup target add x86_64-unknown-linux-gnu
cargo build --release --target x86_64-unknown-linux-gnu
```

**Windows (x86_64)**
```bash
rustup target add x86_64-pc-windows-gnu
cargo build --release --target x86_64-pc-windows-gnu
```

### Installation

#### System-Wide Installation (Linux/macOS)

```bash
# Build release
cargo build --release

# Copy to system library directory
# macOS
sudo cp target/release/libmurkysql.dylib /usr/local/lib/

# Linux
sudo cp target/release/libmurkysql.so /usr/local/lib/
sudo ldconfig
```

#### Application Bundle

```bash
# Include extension with your application
cp target/release/libmurkysql.* ./app/lib/
```

### Loading the Extension

#### From SQLite CLI

```sql
-- Load extension
.load ./libmurkysql

-- Verify installation
SELECT murkysql_version();
```

#### From Application Code

**Python (sqlite3)**
```python
import sqlite3

conn = sqlite3.connect(':memory:')
conn.enable_load_extension(True)
conn.load_extension('./libmurkysql')

# Verify
cursor = conn.execute("SELECT murkysql_version()")
print(cursor.fetchone())
```

**Node.js (better-sqlite3)**
```javascript
const Database = require('better-sqlite3');
const db = new Database(':memory:');

db.loadExtension('./libmurkysql');

// Verify
const version = db.prepare('SELECT murkysql_version()').get();
console.log(version);
```

**Rust (rusqlite)**
```rust
use rusqlite::{Connection, LoadExtensionGuard};

let conn = Connection::open(":memory:")?;

unsafe {
    let _guard = LoadExtensionGuard::new(&conn)?;
    conn.load_extension("./libmurkysql", None)?;
}

// Verify
let version: String = conn.query_row(
    "SELECT murkysql_version()",
    [],
    |row| row.get(0)
)?;
println!("Version: {}", version);
```

**Go (mattn/go-sqlite3)**
```go
import (
    "database/sql"
    _ "github.com/mattn/go-sqlite3"
)

db, err := sql.Open("sqlite3", ":memory:")
if err != nil {
    panic(err)
}

_, err = db.Exec("SELECT load_extension('./libmurkysql')")
if err != nil {
    panic(err)
}

// Verify
var version string
err = db.QueryRow("SELECT murkysql_version()").Scan(&version)
```

## Configuration

### Environment Variables

```bash
# Enable debug logging
export MURKYSQL_LOG_LEVEL=debug

# Set memory budget (in MB)
export MURKYSQL_MEMORY_BUDGET=100

# Set cache size
export MURKYSQL_CACHE_SIZE=10
```

### Runtime Configuration

```sql
-- Configure HNSW parameters
-- (These would be set via virtual table options)
CREATE VIRTUAL TABLE vectors USING murkysql(
    dimension=384,
    index_type='hnsw',
    m=16,
    ef_construction=200,
    ef_search=50
);
```

## Performance Tuning

### Memory Configuration

**Low Memory (Mobile)**
```sql
-- Use lazy loading with small cache
-- Memory budget: 50MB
-- Cache: 5 indexes
```

**Balanced (Desktop)**
```sql
-- Standard configuration
-- Memory budget: 100MB
-- Cache: 10 indexes
```

**High Performance (Server)**
```sql
-- Large cache, no eviction
-- Memory budget: 1GB
-- Cache: 100 indexes
```

### Index Parameters

**Fast Build, Lower Recall**
```
m=8
ef_construction=100
ef_search=30
```

**Balanced**
```
m=16
ef_construction=200
ef_search=50
```

**High Recall, Slower Build**
```
m=32
ef_construction=400
ef_search=100
```

## Monitoring

### Performance Metrics

```sql
-- Query performance
SELECT 
    query_time_ms,
    vectors_scanned,
    results_returned
FROM murkysql_stats;
```

### Health Checks

```sql
-- Verify extension is loaded
SELECT murkysql_version();

-- Check index status
SELECT 
    table_name,
    index_type,
    vector_count,
    memory_usage_mb
FROM murkysql_indexes;
```

## Security

### Best Practices

1. **Validate Input Vectors**
   - Check dimensions match expected
   - Validate numeric ranges
   - Sanitize user input

2. **Resource Limits**
   - Set memory budgets
   - Limit query result sizes
   - Timeout long-running queries

3. **Access Control**
   - Use SQLite's built-in permissions
   - Restrict extension loading
   - Audit vector operations

### Example: Input Validation

```sql
-- Validate vector dimension
CREATE TRIGGER validate_vector_dim
BEFORE INSERT ON vectors
BEGIN
    SELECT CASE
        WHEN length(NEW.embedding) != 384 * 4
        THEN RAISE(ABORT, 'Invalid vector dimension')
    END;
END;
```

## Troubleshooting

### Extension Won't Load

**Error: "cannot open shared object file"**
```bash
# Check library path
export LD_LIBRARY_PATH=/path/to/lib:$LD_LIBRARY_PATH

# Or install system-wide
sudo cp libmurkysql.so /usr/local/lib/
sudo ldconfig
```

**Error: "undefined symbol"**
```bash
# Check dependencies
ldd libmurkysql.so

# Rebuild with static linking
cargo build --release --features static
```

### Poor Performance

**Slow Queries**
1. Increase `ef_search` parameter
2. Check if index is built
3. Verify SIMD is enabled
4. Profile with `EXPLAIN QUERY PLAN`

**High Memory Usage**
1. Enable lazy loading
2. Reduce cache size
3. Use quantization
4. Memory-map large datasets

**Low Recall**
1. Increase `ef_construction`
2. Increase `m` parameter
3. Use flat index for exact search
4. Verify vector normalization

### Build Issues

**Compilation Errors**
```bash
# Update Rust
rustup update

# Clean build
cargo clean
cargo build --release

# Check dependencies
cargo tree
```

**Link Errors**
```bash
# Install required libraries
# macOS
brew install sqlite

# Linux
sudo apt-get install libsqlite3-dev

# Verify pkg-config
pkg-config --libs sqlite3
```

## Backup and Recovery

### Backup Strategy

```bash
# Backup SQLite database (includes vectors)
sqlite3 mydb.db ".backup mydb_backup.db"

# Backup index files separately
cp -r indexes/ indexes_backup/
```

### Recovery

```bash
# Restore database
cp mydb_backup.db mydb.db

# Rebuild indexes if needed
sqlite3 mydb.db "SELECT murkysql_rebuild_indexes()"
```

## Upgrading

### Version Compatibility

- **Patch versions (0.1.x)**: Binary compatible
- **Minor versions (0.x.0)**: Rebuild indexes recommended
- **Major versions (x.0.0)**: Breaking changes, full migration required

### Migration Process

```bash
# 1. Backup current database
sqlite3 mydb.db ".backup mydb_backup.db"

# 2. Export vectors
sqlite3 mydb.db "SELECT id, embedding FROM vectors" > vectors.csv

# 3. Upgrade extension
cargo build --release
cp target/release/libmurkysql.* /usr/local/lib/

# 4. Rebuild indexes
sqlite3 mydb.db "SELECT murkysql_rebuild_indexes()"

# 5. Verify
sqlite3 mydb.db "SELECT murkysql_version()"
```

## Production Checklist

- [ ] Built with `--release` flag
- [ ] Stripped binary for size
- [ ] Tested on target platform
- [ ] Performance benchmarked
- [ ] Memory limits configured
- [ ] Monitoring enabled
- [ ] Backup strategy in place
- [ ] Security review completed
- [ ] Documentation updated
- [ ] Health checks configured

## Support

### Getting Help

- **Documentation**: See README.md, ARCHITECTURE.md, PERFORMANCE.md
- **Examples**: Check examples/ directory
- **Issues**: Report bugs on GitHub
- **Performance**: See PERFORMANCE.md for tuning

### Reporting Issues

Include:
1. murkysql version (`SELECT murkysql_version()`)
2. Platform and architecture
3. SQLite version
4. Minimal reproduction case
5. Performance metrics if applicable

## License

murkysql is dual-licensed under MIT OR Apache-2.0.

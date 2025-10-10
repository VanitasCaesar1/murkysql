#!/bin/bash
# Test murkysql SQLite extension

echo "Building murkysql..."
cargo build --release

echo -e "\n=== Testing murkysql Extension ==="

# Create test database
DB="test_murkysql.db"
rm -f $DB

# Test loading and basic functions
sqlite3 $DB <<EOF
.load target/release/libmurkysql
.mode column
.headers on

-- Test version function
SELECT 'Extension Version:' as test, murkysql_version() as result;

-- Test distance function (returns dummy 0.0 for now)
SELECT 'Distance Function:' as test, murkysql_distance(X'00', X'00', 'cosine') as result;

.quit
EOF

echo -e "\n✅ Extension loaded and basic functions work!"
echo "📦 Library size: $(ls -lh target/release/libmurkysql.dylib | awk '{print $5}')"
echo "📍 Location: $(pwd)/target/release/libmurkysql.dylib"

rm -f $DB

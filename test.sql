-- Test murkysql extension
.load target/release/libmurkysql

-- Check version
SELECT murkysql_version() AS version;

-- Test distance function (basic implementation)
SELECT murkysql_distance(
    X'00000000',  -- placeholder vector 1
    X'00000000',  -- placeholder vector 2
    'cosine'
) AS distance;

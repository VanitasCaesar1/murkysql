//! SQLite C FFI bindings

use libsqlite3_sys as ffi;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use crate::vector::{Vector, DistanceMetric};
use crate::distance::compute_distance;

/// SQLite result codes
const SQLITE_OK: c_int = 0;
const SQLITE_ERROR: c_int = 1;

/// SQLite extension entry point
#[no_mangle]
pub unsafe extern "C" fn sqlite3_murkysql_init(
    db: *mut ffi::sqlite3,
    err_msg: *mut *mut c_char,
    _api: *mut ffi::sqlite3_api_routines,
) -> c_int {
    match murkysql_init_internal(db) {
        Ok(_) => SQLITE_OK,
        Err(e) => {
            let msg = CString::new(format!("murkysql initialization failed: {}", e))
                .unwrap_or_else(|_| CString::new("murkysql initialization failed").unwrap());
            *err_msg = msg.into_raw();
            SQLITE_ERROR
        }
    }
}

/// Internal initialization
unsafe fn murkysql_init_internal(db: *mut ffi::sqlite3) -> Result<(), String> {
    register_functions(db)?;
    crate::vtab::register_vtab_module(db)?;
    Ok(())
}

/// Register SQL functions
unsafe fn register_functions(db: *mut ffi::sqlite3) -> Result<(), String> {
    // Register murkysql_version()
    register_function(db, "murkysql_version", 0, murkysql_version_func)?;
    
    // Register murkysql_distance(vec1, vec2, metric)
    register_function(db, "murkysql_distance", 3, murkysql_distance_func)?;
    
    // Register murkysql_similarity(vec1, vec2, metric)
    register_function(db, "murkysql_similarity", 3, murkysql_similarity_func)?;
    
    // Register murkysql_normalize(vec)
    register_function(db, "murkysql_normalize", 1, murkysql_normalize_func)?;
    
    // Register murkysql_quantize(vec, type)
    register_function(db, "murkysql_quantize", 2, murkysql_quantize_func)?;

    Ok(())
}

/// Helper to register a function
unsafe fn register_function(
    db: *mut ffi::sqlite3,
    name: &str,
    nargs: c_int,
    func: unsafe extern "C" fn(*mut ffi::sqlite3_context, c_int, *mut *mut ffi::sqlite3_value),
) -> Result<(), String> {
    let name_cstr = CString::new(name).unwrap();
    let result = ffi::sqlite3_create_function_v2(
        db,
        name_cstr.as_ptr(),
        nargs,
        ffi::SQLITE_UTF8 | ffi::SQLITE_DETERMINISTIC,
        std::ptr::null_mut(),
        Some(func),
        None,
        None,
        None,
    );

    if result != SQLITE_OK {
        return Err(format!("Failed to register {}: {}", name, result));
    }
    
    Ok(())
}

/// Implementation of murkysql_version()
unsafe extern "C" fn murkysql_version_func(
    ctx: *mut ffi::sqlite3_context,
    _argc: c_int,
    _argv: *mut *mut ffi::sqlite3_value,
) {
    let version = CString::new(crate::VERSION).unwrap();
    ffi::sqlite3_result_text(
        ctx,
        version.as_ptr(),
        -1,
        ffi::SQLITE_TRANSIENT(),
    );
}

/// Implementation of murkysql_distance(vec1, vec2, metric)
unsafe extern "C" fn murkysql_distance_func(
    ctx: *mut ffi::sqlite3_context,
    argc: c_int,
    argv: *mut *mut ffi::sqlite3_value,
) {
    if argc != 3 {
        let err = CString::new("murkysql_distance requires 3 arguments").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }

    // Extract vector 1 from BLOB
    let vec1_blob = ffi::sqlite3_value_blob(*argv.add(0));
    let vec1_len = ffi::sqlite3_value_bytes(*argv.add(0));
    
    if vec1_blob.is_null() || vec1_len == 0 {
        let err = CString::new("First argument must be a vector BLOB").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let vec1_slice = std::slice::from_raw_parts(vec1_blob as *const u8, vec1_len as usize);
    let vec1 = match Vector::from_blob(vec1_slice) {
        Ok(v) => v,
        Err(e) => {
            let err = CString::new(format!("Invalid vector 1: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Extract vector 2 from BLOB
    let vec2_blob = ffi::sqlite3_value_blob(*argv.add(1));
    let vec2_len = ffi::sqlite3_value_bytes(*argv.add(1));
    
    if vec2_blob.is_null() || vec2_len == 0 {
        let err = CString::new("Second argument must be a vector BLOB").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let vec2_slice = std::slice::from_raw_parts(vec2_blob as *const u8, vec2_len as usize);
    let vec2 = match Vector::from_blob(vec2_slice) {
        Ok(v) => v,
        Err(e) => {
            let err = CString::new(format!("Invalid vector 2: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Check dimension match
    if vec1.dimension() != vec2.dimension() {
        let err = CString::new(format!(
            "Dimension mismatch: {} vs {}",
            vec1.dimension(),
            vec2.dimension()
        )).unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }

    // Extract metric
    let metric_ptr = ffi::sqlite3_value_text(*argv.add(2));
    if metric_ptr.is_null() {
        let err = CString::new("Third argument must be a metric string").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let metric_str = CStr::from_ptr(metric_ptr as *const c_char);
    let metric = match metric_str.to_str() {
        Ok(s) => match DistanceMetric::from_str(s) {
            Ok(m) => m,
            Err(e) => {
                let err = CString::new(format!("Invalid metric: {}", e)).unwrap();
                ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
                return;
            }
        },
        Err(_) => {
            let err = CString::new("Invalid metric string encoding").unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Compute distance
    let distance = compute_distance(&vec1, &vec2, metric);
    ffi::sqlite3_result_double(ctx, distance as f64);
}

/// Implementation of murkysql_similarity(vec1, vec2, metric)
unsafe extern "C" fn murkysql_similarity_func(
    ctx: *mut ffi::sqlite3_context,
    argc: c_int,
    argv: *mut *mut ffi::sqlite3_value,
) {
    if argc != 3 {
        let err = CString::new("murkysql_similarity requires 3 arguments").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }

    // Extract vectors and metric (same as distance)
    let vec1_blob = ffi::sqlite3_value_blob(*argv.add(0));
    let vec1_len = ffi::sqlite3_value_bytes(*argv.add(0));
    
    if vec1_blob.is_null() || vec1_len == 0 {
        let err = CString::new("First argument must be a vector BLOB").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let vec1_slice = std::slice::from_raw_parts(vec1_blob as *const u8, vec1_len as usize);
    let vec1 = match Vector::from_blob(vec1_slice) {
        Ok(v) => v,
        Err(e) => {
            let err = CString::new(format!("Invalid vector 1: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    let vec2_blob = ffi::sqlite3_value_blob(*argv.add(1));
    let vec2_len = ffi::sqlite3_value_bytes(*argv.add(1));
    
    if vec2_blob.is_null() || vec2_len == 0 {
        let err = CString::new("Second argument must be a vector BLOB").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let vec2_slice = std::slice::from_raw_parts(vec2_blob as *const u8, vec2_len as usize);
    let vec2 = match Vector::from_blob(vec2_slice) {
        Ok(v) => v,
        Err(e) => {
            let err = CString::new(format!("Invalid vector 2: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    if vec1.dimension() != vec2.dimension() {
        let err = CString::new(format!(
            "Dimension mismatch: {} vs {}",
            vec1.dimension(),
            vec2.dimension()
        )).unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }

    let metric_ptr = ffi::sqlite3_value_text(*argv.add(2));
    if metric_ptr.is_null() {
        let err = CString::new("Third argument must be a metric string").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let metric_str = CStr::from_ptr(metric_ptr as *const c_char);
    let metric = match metric_str.to_str() {
        Ok(s) => match DistanceMetric::from_str(s) {
            Ok(m) => m,
            Err(e) => {
                let err = CString::new(format!("Invalid metric: {}", e)).unwrap();
                ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
                return;
            }
        },
        Err(_) => {
            let err = CString::new("Invalid metric string encoding").unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Compute similarity (1 - distance for cosine, 1/(1+distance) for others)
    let distance = compute_distance(&vec1, &vec2, metric);
    let similarity = match metric {
        DistanceMetric::Cosine => 1.0 - distance,
        DistanceMetric::DotProduct => distance, // Dot product is already similarity
        _ => 1.0 / (1.0 + distance),
    };
    
    ffi::sqlite3_result_double(ctx, similarity as f64);
}

/// Implementation of murkysql_normalize(vec)
unsafe extern "C" fn murkysql_normalize_func(
    ctx: *mut ffi::sqlite3_context,
    argc: c_int,
    argv: *mut *mut ffi::sqlite3_value,
) {
    if argc != 1 {
        let err = CString::new("murkysql_normalize requires 1 argument").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }

    let vec_blob = ffi::sqlite3_value_blob(*argv.add(0));
    let vec_len = ffi::sqlite3_value_bytes(*argv.add(0));
    
    if vec_blob.is_null() || vec_len == 0 {
        let err = CString::new("Argument must be a vector BLOB").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let vec_slice = std::slice::from_raw_parts(vec_blob as *const u8, vec_len as usize);
    let mut vec = match Vector::from_blob(vec_slice) {
        Ok(v) => v,
        Err(e) => {
            let err = CString::new(format!("Invalid vector: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Normalize the vector
    vec.normalize();
    
    // Serialize back to blob
    match vec.to_blob() {
        Ok(blob) => {
            ffi::sqlite3_result_blob(
                ctx,
                blob.as_ptr() as *const c_void,
                blob.len() as c_int,
                ffi::SQLITE_TRANSIENT(),
            );
        }
        Err(e) => {
            let err = CString::new(format!("Failed to serialize vector: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        }
    }
}

/// Implementation of murkysql_quantize(vec, type)
unsafe extern "C" fn murkysql_quantize_func(
    ctx: *mut ffi::sqlite3_context,
    argc: c_int,
    argv: *mut *mut ffi::sqlite3_value,
) {
    if argc != 2 {
        let err = CString::new("murkysql_quantize requires 2 arguments").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }

    let vec_blob = ffi::sqlite3_value_blob(*argv.add(0));
    let vec_len = ffi::sqlite3_value_bytes(*argv.add(0));
    
    if vec_blob.is_null() || vec_len == 0 {
        let err = CString::new("First argument must be a vector BLOB").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let vec_slice = std::slice::from_raw_parts(vec_blob as *const u8, vec_len as usize);
    let vec = match Vector::from_blob(vec_slice) {
        Ok(v) => v,
        Err(e) => {
            let err = CString::new(format!("Invalid vector: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Extract quantization type
    let type_ptr = ffi::sqlite3_value_text(*argv.add(1));
    if type_ptr.is_null() {
        let err = CString::new("Second argument must be a type string").unwrap();
        ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        return;
    }
    
    let type_str = CStr::from_ptr(type_ptr as *const c_char);
    let quantized = match type_str.to_str() {
        Ok("f16") | Ok("float16") => vec.quantize_f16(),
        Ok("i8") | Ok("int8") => vec.quantize_i8(),
        Ok("binary") => vec.binarize(),
        Ok(t) => {
            let err = CString::new(format!("Unknown quantization type: {}", t)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
        Err(_) => {
            let err = CString::new("Invalid type string encoding").unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
            return;
        }
    };

    // Serialize back to blob
    match quantized.to_blob() {
        Ok(blob) => {
            ffi::sqlite3_result_blob(
                ctx,
                blob.as_ptr() as *const c_void,
                blob.len() as c_int,
                ffi::SQLITE_TRANSIENT(),
            );
        }
        Err(e) => {
            let err = CString::new(format!("Failed to serialize vector: {}", e)).unwrap();
            ffi::sqlite3_result_error(ctx, err.as_ptr(), -1);
        }
    }
}

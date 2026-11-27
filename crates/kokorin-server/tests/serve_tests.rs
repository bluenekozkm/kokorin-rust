//! Real-socket tests for the serve entrypoint: the server
//! binds `127.0.0.1:0`, serves the API endpoints, and mounts the built SPA
//! when the static dir exists. CPU-only — no GPU, no weights, no job runs.

use kokorin_config::Config;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn test_config() -> Config {
    Config::from_str(
        "[models.dit]\n\
         path = \"/models/dit.gguf\"\n\
         \n\
         [models.text_encoder]\n\
         lm = \"/models/lm.gguf\"\n\
         mmproj = \"/models/mmproj.gguf\"\n\
         \n\
         [models.vae]\n\
         path = \"/models/vae.safetensors\"\n",
    )
    .expect("test config must parse")
}

/// Minimal raw HTTP/1.1 GET over a fresh connection (`Connection: close`).
/// Returns (status, full head, body bytes).
async fn http_get(addr: SocketAddr, path: &str) -> (u16, String, Vec<u8>) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP head terminator");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head, raw[split + 4..].to_vec())
}

/// Starts the server on an ephemeral port with its own temp data dir.
/// The returned dir must outlive the spawned server.
async fn start_server(
    static_dir: PathBuf,
) -> (SocketAddr, tokio::task::JoinHandle<()>, tempfile::TempDir) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let data = tempfile::tempdir().unwrap();
    // The server receives an owned path clone; the TempDir stays with the
    // caller so the directory outlives the spawned server.
    let data_path = data.path().to_path_buf();
    let handle = tokio::spawn(async move {
        let _ = kokorin_server::serve_on_listener(
            listener,
            test_config(),
            static_dir,
            data_path,
            false,
        )
        .await;
    });
    (addr, handle, data)
}

#[tokio::test]
async fn serve_answers_api_when_static_dir_is_absent() {
    let (addr, handle, _data) = start_server(PathBuf::from("/nonexistent/kokorin-web-dist")).await;

    let (status, _head, body) = http_get(addr, "/api/config").await;
    assert_eq!(status, 200);
    let body_str = String::from_utf8_lossy(&body).to_string();
    assert!(body_str.contains("\"status\":\"ok\""), "{body_str}");
    assert!(
        !body_str.contains("/models/"),
        "no weight paths: {body_str}"
    );

    // Without a static dir there is no SPA at the root: plain API-only 404.
    let (status, _, _) = http_get(addr, "/").await;
    assert_eq!(status, 404);

    handle.abort();
}

#[tokio::test]
async fn serve_serves_spa_from_dummy_static_dir() {
    let static_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        static_dir.path().join("index.html"),
        b"<html>kokorin-spa-entry</html>",
    )
    .unwrap();
    std::fs::create_dir_all(static_dir.path().join("assets")).unwrap();
    std::fs::write(static_dir.path().join("assets/app.js"), b"console.log(1);").unwrap();

    let (addr, handle, _data) = start_server(static_dir.path().to_path_buf()).await;

    // Root serves the SPA entry.
    let (status, _, body) = http_get(addr, "/").await;
    assert_eq!(status, 200);
    assert!(String::from_utf8_lossy(&body).contains("kokorin-spa-entry"));

    // /static/* serves files from the static dir.
    let (status, _, body) = http_get(addr, "/static/index.html").await;
    assert_eq!(status, 200);
    assert!(String::from_utf8_lossy(&body).contains("kokorin-spa-entry"));
    let (status, _, body) = http_get(addr, "/static/assets/app.js").await;
    assert_eq!(status, 200);
    assert_eq!(body, b"console.log(1);");

    // Unknown paths fall back to the SPA entry (client-side routing).
    let (status, _, body) = http_get(addr, "/library/42").await;
    assert_eq!(status, 200);
    assert!(String::from_utf8_lossy(&body).contains("kokorin-spa-entry"));

    // The API keeps working alongside the SPA.
    let (status, _, body) = http_get(addr, "/api/metrics").await;
    assert_eq!(status, 200);
    assert!(String::from_utf8_lossy(&body).contains("gpu_busy_percent"));

    handle.abort();
}

#[tokio::test]
async fn serve_fails_loud_on_unbindable_address() {
    let err = kokorin_server::serve(
        test_config(),
        "256.256.256.256:1".to_string(),
        PathBuf::from("web/dist"),
        PathBuf::from("data"),
        false,
    )
    .await;
    match err {
        Err(kokorin_server::ServerError::Internal(msg)) => {
            assert!(msg.contains("cannot bind"), "{msg}");
        }
        other => panic!("expected bind failure, got {other:?}"),
    }
}

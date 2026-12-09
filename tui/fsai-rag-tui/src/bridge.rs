use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::protocol::{BridgeRequest, BridgeResponse};

pub trait RagBackend {
    fn send(&mut self, request: &BridgeRequest) -> Result<BridgeResponse, String>;
}

pub struct PythonStdioBridge {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl PythonStdioBridge {
    pub fn spawn(
        python_bin: &str,
        script_path: &str,
        backend: &str,
        index_path: &str,
        qdrant_url: Option<&str>,
        collection: &str,
        use_llm: bool,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(python_bin);
        cmd.env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .arg("-u")
            .arg(script_path)
            .arg("--json-stdio")
            .arg("--backend")
            .arg(backend)
            .arg("--index")
            .arg(index_path)
            .arg("--collection")
            .arg(collection)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        if let Some(url) = qdrant_url {
            cmd.arg("--qdrant-url").arg(url);
        }
        if use_llm {
            cmd.arg("--use-llm");
        }

        let mut child = cmd
            .spawn()
            .map_err(|err| format!("Failed to spawn Python RAG bridge ({python_bin}): {err}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to open bridge stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to open bridge stdout".to_string())?;

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }
}

impl RagBackend for PythonStdioBridge {
    fn send(&mut self, request: &BridgeRequest) -> Result<BridgeResponse, String> {
        let line = serde_json::to_string(request)
            .map_err(|err| format!("Failed to serialize request: {err}"))?;
        writeln!(self.stdin, "{line}")
            .and_then(|_| self.stdin.flush())
            .map_err(|err| format!("Failed writing to RAG bridge: {err}"))?;

        let mut response_line = String::new();
        let bytes = self
            .stdout
            .read_line(&mut response_line)
            .map_err(|err| format!("Failed reading from RAG bridge: {err}"))?;
        if bytes == 0 {
            return Err("RAG bridge process closed stdout unexpectedly.".to_string());
        }

        serde_json::from_str::<BridgeResponse>(response_line.trim())
            .map_err(|err| format!("Invalid JSON from RAG bridge: {err}"))
    }
}

impl Drop for PythonStdioBridge {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

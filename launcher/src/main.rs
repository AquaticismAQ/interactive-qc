use std::io;
use std::process::ExitCode;

#[cfg(windows)]
fn run() -> io::Result<ExitCode> {
    use std::io::Write;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    let executable = std::env::current_exe()?;
    let app = executable.with_file_name("interactive-qc.exe");
    if !app.is_file() {
        eprintln!(
            "Cannot find interactive-qc.exe next to the launcher: {}",
            app.display()
        );
        eprintln!("Press Enter to close.");
        let _ = io::stdin().read_line(&mut String::new());
        return Ok(ExitCode::FAILURE);
    }

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let script = std::env::temp_dir().join(format!(
        "interactive-qc-setup-{}-{unique}.ps1",
        std::process::id()
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&script)?;
    file.write_all(include_bytes!("setup.ps1"))?;
    drop(file);
    let status = Command::new("powershell.exe")
        .args([
            "-NoLogo",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script)
        .env("INTERACTIVE_QC_APP_EXE", app)
        .status()?;
    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(not(windows))]
fn run() -> io::Result<ExitCode> {
    eprintln!("The setup launcher currently supports Windows x86-64 only.");
    Ok(ExitCode::FAILURE)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("Could not start setup: {error}");
            ExitCode::FAILURE
        }
    }
}

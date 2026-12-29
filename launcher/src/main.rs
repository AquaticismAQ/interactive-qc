use std::{env, io, process::Command};

fn main() -> io::Result<()> {
    let app = env::current_exe()?.with_file_name("interactive-qc.exe");
    Command::new(app).args(env::args_os().skip(1)).spawn()?;
    Ok(())
}

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use deck_core::{Index, Recognizer, index};

const USAGE: &str = "usage:
  deckrec index --catalog DIR --out FILE [--langs en,de,...]
  deckrec recognize --index FILE [--json] IMAGE...";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("index") => cmd_index(&args[1..]),
        Some("recognize") => cmd_recognize(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn value(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn cmd_index(args: &[String]) -> ExitCode {
    let (Some(catalog), Some(out)) = (value(args, "--catalog"), value(args, "--out")) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let langs: Vec<String> = value(args, "--langs").unwrap_or_else(|| "en".into()).split(',').map(String::from).collect();
    let start = Instant::now();
    match index::build(&PathBuf::from(catalog), &langs, &PathBuf::from(out)) {
        Ok((refs, skipped)) => {
            eprintln!("indexed {refs} references ({skipped} skipped) in {:.1}s", start.elapsed().as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("index build failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_recognize(args: &[String]) -> ExitCode {
    let Some(index_path) = value(args, "--index") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let json = args.iter().any(|a| a == "--json");
    let images: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && args.get(i.wrapping_sub(1)).is_none_or(|p| p != "--index"))
        .map(|(_, a)| a)
        .collect();

    let start = Instant::now();
    let index = match Index::load(&PathBuf::from(index_path)) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("cannot load index: {e}");
            return ExitCode::FAILURE;
        }
    };
    let recognizer = Recognizer::new(index);
    eprintln!("loaded {} references in {:.1}s", recognizer.index().refs.len(), start.elapsed().as_secs_f64());

    let mut status = ExitCode::SUCCESS;
    for path in images {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{path}: {e}");
                status = ExitCode::FAILURE;
                continue;
            }
        };
        let t = Instant::now();
        let result = recognizer.recognize(&bytes);
        let millis = t.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(r) if json => {
                let mut v = serde_json::to_value(&r).expect("serializable");
                v["path"] = path.as_str().into();
                v["millis"] = millis.into();
                println!("{v}");
            }
            Ok(r) => match (&r.text, &r.reason) {
                (Some(text), _) => print!("{text}"), // already newline-terminated
                (None, reason) => println!("Couldn't read this image ({})", reason.as_deref().unwrap_or("unknown")),
            },
            Err(e) => {
                if json {
                    println!("{}", serde_json::json!({"path": path, "outcome": "error", "reason": e.to_string(), "millis": millis}));
                } else {
                    eprintln!("{path}: {e}");
                }
                status = ExitCode::FAILURE;
            }
        }
    }
    status
}

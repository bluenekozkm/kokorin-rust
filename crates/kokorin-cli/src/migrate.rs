//! One-time import of the legacy per-job data layout into the unified store.
//!
//! Legacy layout of the retired per-job directories:
//! `<data>/embed_cache.bin` (pretty-JSON `EmbedCache`),
//! `<data>/history.json` (a `{"jobs": [...]}` object),
//! `<data>/uploads/<job_id>/ref*.png` and `<outputs>/<job_id>/output.png` +
//! `previews/step_NNN.png`. Everything is imported programmatically; the
//! originals are then archived under `<data_dir>/legacy/` preserving their
//! relative structure. Re-running is safe: identical bytes dedupe by hash and
//! rows are upserted by key.

use std::path::{Path, PathBuf};

use kokorin_store::{JobRow, Store};

use crate::args::MigrateArgs;

/// Runs the legacy import and prints one summary block per source.
pub fn run_migrate(args: &MigrateArgs) -> Result<(), Box<dyn std::error::Error>> {
    let store = Store::open(args.data_dir.clone())?;
    println!("Migrating legacy data into {}", store.data_dir().display());

    let embeds = migrate_embed_cache(&args.data_dir, &store)?;
    println!("embed cache: {embeds} entries imported");

    let jobs = migrate_history(&args.data_dir, &store)?;
    println!("job history: {jobs} records imported");

    let (output_files, previews) = migrate_outputs(&args.outputs_dir, &store)?;
    println!("outputs: {output_files} output PNG(s), {previews} preview(s) imported");

    let refs = migrate_uploads(&args.data_dir, &store)?;
    println!("reference uploads: {refs} file(s) imported");

    if args.keep_originals {
        println!("originals kept in place (--keep-originals)");
    } else {
        let moved = archive_originals(&args.data_dir, &args.outputs_dir)?;
        println!(
            "archived {moved} legacy path(s) under {}",
            legacy_root(&args.data_dir).display()
        );
    }
    Ok(())
}

fn legacy_root(data_dir: &Path) -> PathBuf {
    data_dir.join("legacy")
}

fn migrate_embed_cache(
    data_dir: &Path,
    store: &Store,
) -> Result<usize, Box<dyn std::error::Error>> {
    let path = data_dir.join("embed_cache.bin");
    if !path.is_file() {
        return Ok(0);
    }
    let raw = std::fs::read(&path)?;
    let value: serde_json::Value = match serde_json::from_slice(&raw) {
        Ok(value) => value,
        Err(err) => {
            eprintln!(
                "Warning: {} is unreadable ({err}); skipping",
                path.display()
            );
            return Ok(0);
        }
    };
    let Some(entries) = value.get("entries").and_then(|e| e.as_object()) else {
        eprintln!(
            "Warning: {} has no entries object; skipping",
            path.display()
        );
        return Ok(0);
    };
    let mut count = 0;
    for (key, payload) in entries {
        let bytes = serde_json::to_vec(payload)?;
        store.embed_put(key, &bytes)?;
        count += 1;
    }
    Ok(count)
}

fn migrate_history(data_dir: &Path, store: &Store) -> Result<usize, Box<dyn std::error::Error>> {
    let path = data_dir.join("history.json");
    if !path.is_file() {
        return Ok(0);
    }
    let raw = std::fs::read(&path)?;
    let value: serde_json::Value = match serde_json::from_slice(&raw) {
        Ok(value) => value,
        Err(err) => {
            eprintln!(
                "Warning: {} is unreadable ({err}); skipping",
                path.display()
            );
            return Ok(0);
        }
    };
    let Some(jobs) = value.get("jobs").and_then(|j| j.as_array()) else {
        eprintln!("Warning: {} has no jobs array; skipping", path.display());
        return Ok(0);
    };
    let mut count = 0;
    for job in jobs {
        let Some(job_id) = job
            .get("job_id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
        else {
            continue;
        };
        let row = JobRow {
            job_id,
            prompt: json_str(job.get("prompt")),
            negative_prompt: json_opt_str(job.get("negative_prompt")),
            seed: json_i64(job.get("seed")),
            steps: json_i64(job.get("steps")),
            height: json_i64(job.get("height")),
            width: json_i64(job.get("width")),
            refs: json_i64(job.get("refs")),
            status: {
                let status = json_str(job.get("status"));
                if status.is_empty() {
                    "done".to_string()
                } else {
                    status
                }
            },
            error: json_opt_str(job.get("error")),
            created_at: json_str(job.get("created_at")),
            duration_ms: {
                let ms = json_i64(job.get("duration_ms"));
                (ms > 0).then_some(ms)
            },
            output_sha: None,
        };
        store.record_job(&row)?;
        count += 1;
    }
    Ok(count)
}

/// Imports `<outputs_dir>/<job_id>/output.png` and `previews/step_NNN.png`.
/// A job directory without a history record gets a minimal `done` row so the
/// artifacts stay addressable through `/image/...`.
fn migrate_outputs(
    outputs_dir: &Path,
    store: &Store,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let mut output_files = 0;
    let mut previews = 0;
    let Ok(dir) = std::fs::read_dir(outputs_dir) else {
        return Ok((0, 0));
    };
    let entries = dir.collect::<Result<Vec<_>, _>>()?;
    for entry in entries {
        let job_dir = entry.path();
        if !job_dir.is_dir() {
            continue;
        }
        let Some(job_id) = entry.file_name().into_string().ok() else {
            continue;
        };
        ensure_job_row(store, &job_id)?;
        let output_path = job_dir.join("output.png");
        if output_path.is_file() {
            let bytes = std::fs::read(&output_path)?;
            let sha = store.put_file(&bytes, "png")?;
            store.set_job_output(&job_id, &sha)?;
            output_files += 1;
        }
        let previews_dir = job_dir.join("previews");
        if let Ok(files) = std::fs::read_dir(&previews_dir) {
            for file in files.flatten() {
                let Some(step) = preview_step(&file.file_name().to_string_lossy()) else {
                    continue;
                };
                let bytes = std::fs::read(file.path())?;
                let sha = store.put_file(&bytes, "png")?;
                store.add_job_preview(&job_id, step, &sha)?;
                previews += 1;
            }
        }
    }
    Ok((output_files, previews))
}

fn ensure_job_row(store: &Store, job_id: &str) -> Result<(), Box<dyn std::error::Error>> {
    if store.job(job_id)?.is_none() {
        store.record_job(&JobRow {
            job_id: job_id.to_string(),
            prompt: String::new(),
            negative_prompt: None,
            seed: 0,
            steps: 0,
            height: 0,
            width: 0,
            refs: 0,
            status: "done".to_string(),
            error: None,
            created_at: String::new(),
            duration_ms: None,
            output_sha: None,
        })?;
    }
    Ok(())
}

/// Imports `<data>/uploads/<job_id>/ref*.png` in upload-index order.
fn migrate_uploads(data_dir: &Path, store: &Store) -> Result<usize, Box<dyn std::error::Error>> {
    let uploads_dir = data_dir.join("uploads");
    let Ok(dir) = std::fs::read_dir(&uploads_dir) else {
        return Ok(0);
    };
    let entries = dir.collect::<Result<Vec<_>, _>>()?;
    let mut count = 0;
    for entry in entries {
        let job_dir = entry.path();
        if !job_dir.is_dir() {
            continue;
        }
        let Some(job_id) = entry.file_name().into_string().ok() else {
            continue;
        };
        let mut files: Vec<(usize, PathBuf)> = std::fs::read_dir(&job_dir)?
            .flatten()
            .filter(|f| f.path().is_file())
            .filter_map(|f| {
                let name = f.file_name().to_string_lossy().to_string();
                let index = ref_index(&name)?;
                Some((index, f.path()))
            })
            .collect();
        files.sort_by_key(|(index, _)| *index);
        for (index, path) in files {
            let bytes = std::fs::read(&path)?;
            let sha = store.put_file(&bytes, "png")?;
            store.add_job_ref(&job_id, index, &sha)?;
            count += 1;
        }
    }
    Ok(count)
}

/// Moves the imported legacy sources under `<data_dir>/legacy/`, preserving
/// their relative structure. Failures are reported, never destructive: a
/// path that cannot be moved stays in place.
fn archive_originals(
    data_dir: &Path,
    outputs_dir: &Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let legacy = legacy_root(data_dir);
    std::fs::create_dir_all(&legacy)?;
    let mut moved = 0;
    for source in [
        data_dir.join("embed_cache.bin"),
        data_dir.join("history.json"),
        data_dir.join("uploads"),
    ] {
        if source.exists() {
            move_path(
                &source,
                &legacy.join(source.file_name().expect("named source")),
            )?;
            moved += 1;
        }
    }
    if outputs_dir.is_dir() {
        for entry in std::fs::read_dir(outputs_dir)?.flatten() {
            let job_dir = entry.path();
            if job_dir.is_dir() {
                move_path(&job_dir, &legacy.join("outputs").join(entry.file_name()))?;
                moved += 1;
            }
        }
    }
    Ok(moved)
}

fn move_path(source: &Path, target: &Path) -> std::io::Result<()> {
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match std::fs::rename(source, target) {
        Ok(()) => Ok(()),
        // Cross-device rename fails; fall back to copy + remove.
        Err(_) => {
            if source.is_dir() {
                copy_dir_all(source, target)?;
                std::fs::remove_dir_all(source)?;
            } else {
                std::fs::copy(source, target)?;
                std::fs::remove_file(source)?;
            }
            Ok(())
        }
    }
}

fn copy_dir_all(source: &Path, target: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(target)?;
    for entry in std::fs::read_dir(source)?.flatten() {
        let entry_target = target.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir_all(&entry.path(), &entry_target)?;
        } else {
            std::fs::copy(entry.path(), entry_target)?;
        }
    }
    Ok(())
}

/// Preview file name `step_NNN.png` → its 0-based denoise step.
fn preview_step(name: &str) -> Option<usize> {
    let stem = name.strip_suffix(".png")?;
    let nn = stem.strip_prefix("step_")?.parse::<usize>().ok()?;
    nn.checked_sub(1)
}

/// Upload index of a reference file name: `ref.png` → 0, `ref-NN.png` → NN-1;
/// other names are not references.
fn ref_index(name: &str) -> Option<usize> {
    let stem = name.strip_suffix(".png").unwrap_or(name);
    if stem == "ref" {
        return Some(0);
    }
    stem.strip_prefix("ref-")
        .and_then(|rest| rest.parse::<usize>().ok())
        .and_then(|n| n.checked_sub(1))
}

fn json_str(value: Option<&serde_json::Value>) -> String {
    value
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string()
}

fn json_opt_str(value: Option<&serde_json::Value>) -> Option<String> {
    value.and_then(|v| v.as_str()).map(str::to_string)
}

fn json_i64(value: Option<&serde_json::Value>) -> i64 {
    value
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_u64().map(|u| u.min(i64::MAX as u64) as i64))
        })
        .unwrap_or(0)
}

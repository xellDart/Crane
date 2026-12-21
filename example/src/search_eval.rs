//! Quick search sanity check: encode a page dir + several queries, score, and
//! print top-5 pages per query. Confirms different queries rank different pages
//! (a poisoned doc returns identical first pages for every query).
//!
//! Usage: search_eval <model_path> <image_dir> [query1] [query2] ...

use anyhow::Result;
use crane_core::models::col_embedder::ColEmbedder;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (model_path, img_dir) = (&args[1], &args[2]);
    let queries: Vec<String> = if args.len() > 3 {
        args[3..].to_vec()
    } else {
        vec![
            "acta de asamblea de accionistas".into(),
            "consejo de administración y facultades".into(),
            "aumento de capital social monto".into(),
            "nombramiento del comisario órgano de vigilancia".into(),
            "objeto social de la sociedad".into(),
        ]
    };

    let mut nums: Vec<(i64, PathBuf)> = std::fs::read_dir(img_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "jpeg" || x == "jpg").unwrap_or(false))
        .map(|p| {
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let n = stem.rsplit('_').next().and_then(|s| s.parse().ok()).unwrap_or(0);
            (n, p)
        })
        .collect();
    nums.sort_by_key(|(n, _)| *n);
    let page_nums: Vec<i64> = nums.iter().map(|(n, _)| *n).collect();
    let paths: Vec<&std::path::Path> = nums.iter().map(|(_, p)| p.as_path()).collect();

    let mut model = ColEmbedder::from_local(model_path, false, true)?;
    model.set_dims(320);
    println!("encoding {} pages...", paths.len());
    let pages = model.encode_images(&paths)?;
    let qrefs: Vec<&str> = queries.iter().map(|s| s.as_str()).collect();
    let qembs = model.encode_queries(&qrefs)?;
    let scores = ColEmbedder::score(&qembs, &pages, 128)?;
    let smat: Vec<Vec<f32>> = scores.to_vec2()?;

    println!("\nTop-5 páginas por query:");
    for (qi, q) in queries.iter().enumerate() {
        let row = &smat[qi];
        let mut idx: Vec<usize> = (0..row.len()).collect();
        idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
        let top: Vec<String> = idx
            .iter()
            .take(5)
            .map(|&i| format!("p{}={:.1}", page_nums[i], row[i]))
            .collect();
        println!("  \"{}\"\n     -> {}", q, top.join(", "));
    }
    Ok(())
}

use tracing::info;

fn main() {
    use tracing_subscriber::{filter::Targets, prelude::*};
    let targets = std::env::var("RUST_LOG")
        .ok()
        .and_then(|filter| filter.parse::<Targets>().ok())
        .unwrap_or_else(|| Targets::new().with_default(tracing::Level::INFO));
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(targets)
        .init();
    info!("starting mcraw4vulkan");

    if let Err(error) = mcraw4vulkan::run_from_env_args() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

use std::time::Duration;

use probe_rs::architecture::arm::component::{PmuCount, PmuEvent};
use probe_rs::config::Registry;
use probe_rs::probe::list::Lister;

use crate::CoreOptions;
use crate::util::common_options::ProbeOptions;

/// Count the cycles and performance events of a Cortex-A9.
///
/// Runs the core for a while, then halts it and prints the counters. This takes over the
/// performance monitoring unit from the firmware.
#[derive(clap::Parser)]
pub struct Cmd {
    #[clap(flatten)]
    shared: CoreOptions,

    #[clap(flatten)]
    common: ProbeOptions,

    /// How long to run the target while counting, in milliseconds.
    #[clap(long, default_value = "1000")]
    duration_ms: u64,

    /// Comma-separated list of the events to count, of which the Cortex-A9 supports 6 at a time.
    #[clap(long, value_delimiter = ',', value_parser = event_parser())]
    events: Vec<PmuEvent>,
}

fn event_parser() -> impl clap::builder::TypedValueParser<Value = PmuEvent> {
    use clap::builder::TypedValueParser as _;

    clap::builder::PossibleValuesParser::new(PmuEvent::ALL.iter().map(|event| event.name()))
        .try_map(|name| name.parse::<PmuEvent>())
}

impl Cmd {
    pub fn run(self, registry: &mut Registry, lister: &Lister) -> anyhow::Result<()> {
        let (mut session, _probe_options) = self.common.simple_attach(registry, lister)?;

        let duration = Duration::from_millis(self.duration_ms);
        let snapshot = session.pmu_profile(self.shared.core, &self.events, duration)?;

        print_count("cycles", snapshot.cycles);
        for (event, count) in snapshot.events {
            print_count(event.name(), count);
        }

        Ok(())
    }
}

fn print_count(name: &str, count: PmuCount) {
    let note = if count.overflowed {
        " (overflowed, use a shorter duration)"
    } else {
        ""
    };
    println!("{name}: {}{note}", count.value);
}

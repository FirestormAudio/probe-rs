use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context as _;
use capstone::{Capstone, Endian, arch::arm::ArchMode, prelude::*};
use probe_rs::CoreStatus;
use probe_rs::architecture::arm::component::{
    TraceMemoryConfig, TraceSink,
    ptm_decoder::{Decoder, Isa, PtmPacket},
};
use probe_rs::config::Registry;
use probe_rs::probe::list::Lister;
use serde_json::json;

use crate::CoreOptions;
use crate::util::common_options::ProbeOptions;
use crate::util::ptm_flow::{CallstackSample, ElfImage, FlowReconstructor, Location};
use crate::util::samply;

/// Read the instruction trace of a Cortex-A9.
///
/// Lets the target run, and then reads the newest part of the trace from the on-chip trace memory.
/// The core is not halted.
///
/// Without any of --decode, --flow, --full-flow, --profile and --samply-output, this outputs the
/// raw Program Flow Trace packets.
#[derive(clap::Parser)]
#[clap(group = clap::ArgGroup::new("view").multiple(true))]
pub struct Cmd {
    #[clap(flatten)]
    shared: CoreOptions,

    #[clap(flatten)]
    common: ProbeOptions,

    /// How long to let the target run before reading the trace, in milliseconds.
    #[clap(long, default_value = "1000")]
    duration_ms: u64,

    /// The trace source to read. The first core has the ID 1.
    #[clap(long, default_value = "1")]
    trace_id: u8,

    /// Print all packets.
    #[clap(long, group = "view")]
    decode: bool,

    /// Print only the packets with an address that execution continued at.
    #[clap(long, group = "view")]
    flow: bool,

    /// Print every executed instruction.
    #[clap(long, group = "view", requires = "elf")]
    full_flow: bool,

    /// Print the functions with the most executed instructions.
    ///
    /// Without --elf, this counts the branch targets in the trace instead.
    #[clap(long, group = "view")]
    profile: bool,

    /// Write the call stacks to this file, as a gzipped profile for the Firefox Profiler or
    /// `samply load`.
    ///
    /// The trace has no information about time, so the profile assumes one instruction per clock
    /// cycle. Functions that were entered before the trace starts are missing from the call stacks.
    #[clap(long, group = "view", requires = "elf", conflicts_with = "continuous")]
    samply_output: Option<PathBuf>,

    /// The firmware, to print the names of functions and to reconstruct the executed instructions.
    #[clap(long)]
    elf: Option<PathBuf>,

    /// Also print the source file and line.
    #[clap(long, requires = "elf")]
    source: bool,

    /// Output format of --decode, --flow and --full-flow.
    #[clap(long, default_value = "text")]
    output_format: OutputFormat,

    /// The number of functions that --profile prints.
    #[clap(long, default_value = "20")]
    top_n: usize,

    /// The number of instructions between two samples of the call stack in --samply-output.
    #[clap(long, default_value = "10", value_parser = clap::value_parser!(u64).range(1..))]
    samply_interval: u64,

    /// The clock frequency of the core in MHz, for the time axis of --samply-output.
    #[clap(long, default_value = "400", value_parser = clap::value_parser!(u64).range(1..))]
    samply_clock_mhz: u64,

    /// Include timestamps in the trace, if the target supports it.
    #[clap(long)]
    timestamps: bool,

    /// Omit the target address of predictable returns from the trace, if the target supports it.
    ///
    /// This makes the trace smaller. The executed instructions can not be reconstructed from it.
    #[clap(long, conflicts_with_all = ["full_flow", "samply_output"])]
    return_stack: bool,

    /// Include the target address of all branches in the trace, not only of indirect ones.
    ///
    /// This makes the trace larger, but more useful without --elf.
    #[clap(long)]
    branch_broadcast: bool,

    /// Repeat until interrupted.
    ///
    /// The target is not traced while the trace is read.
    #[clap(long, requires = "view", conflicts_with = "output")]
    continuous: bool,

    /// Write the raw packets to this file.
    #[clap(long, short = 'o')]
    output: Option<PathBuf>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    /// Human-readable text
    Text,
    /// One JSON object per line
    Json,
}

impl Cmd {
    pub fn run(self, registry: &mut Registry, lister: &Lister) -> anyhow::Result<()> {
        // Report problems with the file before starting the trace.
        let firmware = self.elf.as_deref().map(Firmware::load).transpose()?;
        if self.profile && self.return_stack && firmware.is_some() {
            anyhow::bail!("--profile can not be used with both --elf and --return-stack");
        }
        let image = firmware.as_ref().map(|firmware| &firmware.image);
        let sample_interval = self.samply_output.is_some().then_some(self.samply_interval);
        let mut flow = image
            .filter(|_| self.full_flow || self.profile || self.samply_output.is_some())
            .map(|image| FlowReconstructor::new(image, sample_interval));

        let (mut session, _probe_options) = self.common.clone().simple_attach(registry, lister)?;

        let enabled = session.setup_tracing(
            self.shared.core,
            TraceSink::TraceMemory(TraceMemoryConfig {
                timestamps: self.timestamps,
                return_stack: self.return_stack,
                branch_broadcast: self.branch_broadcast,
            }),
        )?;
        if self.timestamps && !enabled.timestamps {
            eprintln!("Warning: the target does not support timestamps");
        }
        if self.return_stack && !enabled.return_stack {
            eprintln!("Warning: the target does not support the return stack");
        }

        let mut core = session.core(self.shared.core)?;
        if matches!(core.status()?, CoreStatus::Halted(_)) {
            core.run()?;
        }
        drop(core);

        loop {
            std::thread::sleep(Duration::from_millis(self.duration_ms));
            let data = session.read_ptm_trace_data(self.trace_id)?;
            eprintln!("Read {} bytes of trace data", data.len());

            if let Some(path) = &self.output {
                std::fs::write(path, &data)
                    .with_context(|| format!("Failed to write {}", path.display()))?;
            }

            let packets: Vec<_> = Decoder::new(&data).collect();
            let mut instructions = Vec::new();
            if let Some(flow) = &mut flow {
                flow.lose_sync();
                for packet in &packets {
                    flow.process(packet, &mut instructions);
                }
            }

            self.print(&data, &packets, &instructions, firmware.as_ref())?;

            if !self.continuous {
                break;
            }
        }

        if let (Some(path), Some(flow), Some(firmware)) = (&self.samply_output, flow, &firmware) {
            let samples = flow.into_samples();
            anyhow::ensure!(
                !samples.is_empty(),
                "The trace has no instructions that are in the ELF file"
            );
            save_profile(&samples, firmware, path, self.samply_clock_mhz)?;
            eprintln!("Wrote {} samples to {}", samples.len(), path.display());
        }

        Ok(())
    }

    fn print(
        &self,
        data: &[u8],
        packets: &[PtmPacket],
        instructions: &[Location],
        firmware: Option<&Firmware>,
    ) -> anyhow::Result<()> {
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());

        let has_view = self.decode || self.flow || self.full_flow || self.profile;
        if !has_view && self.samply_output.is_none() && self.output.is_none() {
            out.write_all(data)?;
        }

        if self.decode || self.flow {
            let mut timestamp = None;
            for packet in packets {
                if let PtmPacket::Timestamp { value } = packet {
                    timestamp = Some(*value);
                }
                if self.decode || continues_at(packet).is_some() {
                    self.print_packet(&mut out, packet, timestamp, firmware)?;
                }
            }
            if packets.is_empty() {
                eprintln!("The trace has no synchronization point");
            }
        }

        if self.full_flow
            && let Some(firmware) = firmware
        {
            let disassembler = Disassembler::new()?;
            for &location in instructions {
                let text = disassembler.disassemble(&firmware.image, location);
                let symbol = firmware.symbol(location.address, self.source);
                match self.output_format {
                    OutputFormat::Text => {
                        writeln!(out, "{:#010x}  {text}{symbol}", location.address)?;
                    }
                    OutputFormat::Json => {
                        let mut object = json!({
                            "type": "Instruction",
                            "address": format!("{:#010x}", location.address),
                            "isa": location.isa,
                            "text": text,
                        });
                        symbol.add_to_json(&mut object);
                        writeln!(out, "{object}")?;
                    }
                }
            }
        }

        if self.profile {
            // Without the firmware, only the addresses in the trace are known.
            let addresses: Vec<u32> = match firmware {
                Some(_) => instructions.iter().map(|l| l.address).collect(),
                None => packets.iter().filter_map(continues_at).collect(),
            };
            self.print_profile(&mut out, &addresses, firmware)?;
        }

        out.flush()?;
        Ok(())
    }

    fn print_packet(
        &self,
        out: &mut impl Write,
        packet: &PtmPacket,
        timestamp: Option<u64>,
        firmware: Option<&Firmware>,
    ) -> anyhow::Result<()> {
        let symbol = match (packet_address(packet), firmware) {
            (Some(address), Some(firmware)) => firmware.symbol(address, self.source),
            _ => Symbol::default(),
        };

        match self.output_format {
            OutputFormat::Text => {
                write!(out, "{packet}{symbol}")?;
                if let Some(timestamp) = timestamp {
                    write!(out, "  [{timestamp}]")?;
                }
                writeln!(out)?;
            }
            OutputFormat::Json => {
                let mut object = packet_to_json(packet)?;
                symbol.add_to_json(&mut object);
                if let Some(timestamp) = timestamp {
                    object["timestamp"] = timestamp.into();
                }
                writeln!(out, "{object}")?;
            }
        }
        Ok(())
    }

    fn print_profile(
        &self,
        out: &mut impl Write,
        addresses: &[u32],
        firmware: Option<&Firmware>,
    ) -> anyhow::Result<()> {
        let mut address_hits: HashMap<u32, usize> = HashMap::new();
        for &address in addresses {
            *address_hits.entry(address).or_default() += 1;
        }

        let mut function_hits: HashMap<String, usize> = HashMap::new();
        for (address, hits) in address_hits {
            let name = firmware
                .and_then(|firmware| firmware.symbol(address, false).function)
                .unwrap_or_else(|| format!("{address:#010x}"));
            *function_hits.entry(name).or_default() += hits;
        }

        let mut functions: Vec<_> = function_hits.into_iter().collect();
        functions.sort_unstable_by(|(a_name, a), (b_name, b)| b.cmp(a).then(a_name.cmp(b_name)));

        let unit = if firmware.is_some() {
            "instructions"
        } else {
            "branches"
        };
        writeln!(out, "{:>6}  {unit:>12}  function", "%")?;
        for (name, hits) in functions.iter().take(self.top_n) {
            let percent = *hits as f64 / addresses.len() as f64 * 100.0;
            writeln!(out, "{percent:>6.2}  {hits:>12}  {name}")?;
        }
        Ok(())
    }
}

/// The address that execution continued at.
fn continues_at(packet: &PtmPacket) -> Option<u32> {
    match packet {
        PtmPacket::ISync { address, .. } | PtmPacket::Branch { address, .. } => Some(*address),
        _ => None,
    }
}

fn packet_address(packet: &PtmPacket) -> Option<u32> {
    match packet {
        PtmPacket::WaypointUpdate { address, .. } => Some(*address),
        _ => continues_at(packet),
    }
}

fn packet_to_json(packet: &PtmPacket) -> anyhow::Result<serde_json::Value> {
    if let PtmPacket::Atom { .. } = packet {
        return Ok(json!({ "type": "Atom", "atoms": packet.atoms().collect::<String>() }));
    }
    let mut object = serde_json::to_value(packet)?;
    if let Some(address) = packet_address(packet) {
        object["address"] = format!("{address:#010x}").into();
    }
    Ok(object)
}

struct Firmware {
    path: PathBuf,
    elf: Vec<u8>,
    image: ElfImage,
    symbols: addr2line::Loader,
}

impl Firmware {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let context = || format!("Failed to load {}", path.display());
        let elf = std::fs::read(path).with_context(context)?;
        Ok(Self {
            path: path.to_path_buf(),
            image: ElfImage::parse(&elf).with_context(context)?,
            elf,
            symbols: addr2line::Loader::new(path)
                .map_err(|error| anyhow::anyhow!("{error}"))
                .with_context(context)?,
        })
    }

    fn symbol(&self, address: u32, with_source: bool) -> Symbol {
        let address = u64::from(address);
        let from_debug_info = || {
            let frame = self.symbols.find_frames(address).ok()?.next().ok()??;
            Some(frame.function?.demangle().ok()?.into_owned())
        };
        let function =
            from_debug_info().or_else(|| self.symbols.find_symbol(address).map(str::to_string));

        let source = with_source
            .then(|| self.symbols.find_location(address).ok().flatten())
            .flatten()
            .and_then(|location| Some(format!("{}:{}", location.file?, location.line?)));

        Symbol { function, source }
    }
}

#[derive(Default)]
struct Symbol {
    function: Option<String>,
    source: Option<String>,
}

impl Symbol {
    fn add_to_json(&self, object: &mut serde_json::Value) {
        if let Some(function) = &self.function {
            object["function"] = function.as_str().into();
        }
        if let Some(source) = &self.source {
            object["source"] = source.as_str().into();
        }
    }
}

impl std::fmt::Display for Symbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(function) = &self.function {
            write!(f, "  {function}")?;
        }
        if let Some(source) = &self.source {
            write!(f, "  ({source})")?;
        }
        Ok(())
    }
}

struct Disassembler {
    arm: Capstone,
    thumb: Capstone,
}

impl Disassembler {
    fn new() -> anyhow::Result<Self> {
        let build = |mode| {
            Capstone::new()
                .arm()
                .mode(mode)
                .endian(Endian::Little)
                .build()
                .map_err(|error| anyhow::anyhow!("Failed to create the disassembler: {error}"))
        };
        Ok(Self {
            arm: build(ArchMode::Arm)?,
            thumb: build(ArchMode::Thumb)?,
        })
    }

    fn disassemble(&self, image: &ElfImage, location: Location) -> String {
        let disassembler = match location.isa {
            Isa::Thumb => &self.thumb,
            Isa::Arm | Isa::Jazelle => &self.arm,
        };
        let disassemble = || {
            let bytes = image.read(location.address, 4)?;
            let instructions = disassembler
                .disasm_count(bytes, location.address.into(), 1)
                .ok()?;
            let instruction = instructions.first()?;
            let operands = instruction.op_str().unwrap_or_default();
            Some(format!("{} {operands}", instruction.mnemonic()?))
        };
        disassemble().unwrap_or_else(|| "<unknown>".to_string())
    }
}

/// Write the samples as a profile for the Firefox Profiler.
fn save_profile(
    samples: &[CallstackSample],
    firmware: &Firmware,
    output: &Path,
    clock_mhz: u64,
) -> anyhow::Result<()> {
    use fxprof_processed_profile as fxprofpp;

    let timestamp = |instruction: u64| {
        fxprofpp::Timestamp::from_nanos_since_reference(instruction * 1000 / clock_mhz)
    };

    let object = object::File::parse(firmware.elf.as_slice())?;
    let debug_id = samply::debug_id_for_object(&object)
        .context("The ELF file has neither a build ID nor a .text section")?;
    let path = firmware.path.canonicalize()?.display().to_string();
    let name = firmware
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();

    let interval = match samples {
        [first, second, ..] => (second.instruction - first.instruction) * 1000 / clock_mhz,
        _ => 0,
    };
    let mut profile = fxprofpp::Profile::new(
        &name,
        std::time::SystemTime::now().into(),
        Duration::from_nanos(interval.max(1)).into(),
    );
    let category = profile.add_category("ptm", fxprofpp::CategoryColor::Blue);
    let process = profile.add_process(&name, 0, timestamp(0));
    let library = profile.add_lib(fxprofpp::LibraryInfo {
        name: name.clone(),
        debug_name: name,
        path: path.clone(),
        debug_path: path,
        debug_id,
        code_id: None,
        arch: None,
        symbol_table: None,
    });
    let base = samply::relative_address_base(&object);
    profile.add_lib_mapping(process, library, base, u64::MAX, 0);
    let thread = profile.add_thread(process, 0, timestamp(0), true);

    for sample in samples {
        let callers = sample
            .callers
            .iter()
            .map(|&address| fxprofpp::Frame::ReturnAddress(address.into()));
        let current = fxprofpp::Frame::InstructionPointer(sample.address.into());
        let frames = callers.chain([current]).map(|frame| fxprofpp::FrameInfo {
            frame,
            category_pair: category.into(),
            flags: fxprofpp::FrameFlags::empty(),
        });
        let stack = profile.intern_stack_frames(thread, frames);
        profile.add_sample(
            thread,
            timestamp(sample.instruction),
            stack,
            fxprofpp::CpuDelta::ZERO,
            1,
        );
    }

    let file = std::fs::File::create(output)
        .with_context(|| format!("Failed to create {}", output.display()))?;
    let mut writer = std::io::BufWriter::new(flate2::write::GzEncoder::new(
        file,
        flate2::Compression::fast(),
    ));
    serde_json::to_writer(&mut writer, &profile)?;
    writer
        .into_inner()
        .map_err(|error| error.into_error())?
        .finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_has_the_packet_contents() {
        let branch = PtmPacket::Branch {
            address: 0x2000_1000,
            isa: Isa::Thumb,
            exception: Some(14),
        };
        assert_eq!(
            packet_to_json(&branch).unwrap(),
            json!({"type": "Branch", "address": "0x20001000", "isa": "Thumb", "exception": 14})
        );
        let timestamp = PtmPacket::Timestamp { value: 5 };
        assert_eq!(
            packet_to_json(&timestamp).unwrap(),
            json!({"type": "Timestamp", "value": 5})
        );
        let atoms = PtmPacket::Atom {
            executed: 0b01,
            count: 2,
        };
        assert_eq!(
            packet_to_json(&atoms).unwrap(),
            json!({"type": "Atom", "atoms": "EN"})
        );
    }

    #[test]
    fn options_are_consistent() {
        use clap::{CommandFactory as _, Parser as _};

        Cmd::command().debug_assert();
        let parse = |args: &[&str]| Cmd::try_parse_from([&["read-trace"], args].concat()).is_ok();
        assert!(parse(&["--decode", "--flow", "--continuous"]));
        assert!(!parse(&["--continuous"]));
        assert!(!parse(&["--full-flow"]));
        assert!(!parse(&["--full-flow", "--elf", "a", "--return-stack"]));
        assert!(!parse(&[
            "--samply-output",
            "a",
            "--elf",
            "b",
            "--continuous"
        ]));
    }
}

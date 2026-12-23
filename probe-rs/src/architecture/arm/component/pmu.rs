//! Driver for the Performance Monitoring Unit (PMU) of the Cortex-A9.
//!
//! See the Cortex-A9 TRM (ARM DDI 0388I), chapter 11.

use crate::architecture::arm::{ArmDebugInterface, ArmError, memory::CoresightComponent};

// Register offsets, Table 11.1.
const PMXEVCNTR0: u32 = 0x000; // Event counters, one word each
const PMCCNTR: u32 = 0x07C; // Cycle counter
const PMXEVTYPER0: u32 = 0x400; // Event selection of each counter
const PMCNTENSET: u32 = 0xC00; // Counter enable set
const PMCNTENCLR: u32 = 0xC20; // Counter enable clear
const PMOVSR: u32 = 0xC80; // Overflow flags, cleared by writing 1
const PMCR: u32 = 0xE04; // Control register
const PMLAR: u32 = 0xFB0; // Lock access register

const LAR_UNLOCK_KEY: u32 = 0xC5AC_CE55;

const PMCR_ENABLE: u32 = 1 << 0;
const PMCR_RESET_EVENT_COUNTERS: u32 = 1 << 1;
const PMCR_RESET_CYCLE_COUNTER: u32 = 1 << 2;

/// The bit of the cycle counter in PMCNTENSET, PMCNTENCLR and PMOVSR. Bit n is event counter n.
const CYCLE_COUNTER: u32 = 1 << 31;

macro_rules! pmu_events {
    ($($(#[$doc:meta])* $variant:ident = $number:literal, $name:literal;)*) => {
        /// An event that the PMU of the Cortex-A9 counts, Tables 11.5 and 11.6.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum PmuEvent {
            $($(#[$doc])* $variant = $number,)*
        }

        impl PmuEvent {
            /// All events.
            pub const ALL: &[Self] = &[$(Self::$variant,)*];

            /// The name of the event, which [`FromStr`](std::str::FromStr) accepts.
            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)*
                }
            }
        }
    };
}

pmu_events! {
    /// Software increment.
    SoftwareIncrement = 0x00, "sw-incr";
    /// Instruction cache miss.
    L1ICacheRefill = 0x01, "l1i-cache-refill";
    /// Instruction micro TLB miss.
    ItlbRefill = 0x02, "itlb-refill";
    /// Data cache miss.
    L1DCacheRefill = 0x03, "l1d-cache-refill";
    /// Data cache access.
    L1DCacheAccess = 0x04, "l1d-cache";
    /// Data micro TLB miss.
    DtlbRefill = 0x05, "dtlb-refill";
    /// Data read.
    DataRead = 0x06, "ld-retired";
    /// Data write.
    DataWrite = 0x07, "st-retired";
    /// Exception taken.
    ExceptionTaken = 0x09, "exc-taken";
    /// Exception return.
    ExceptionReturn = 0x0A, "exc-return";
    /// Write to the context ID.
    ContextIdRetired = 0x0B, "cid-write-retired";
    /// Software change of the PC.
    SoftwareChangePc = 0x0C, "pc-write-retired";
    /// Immediate branch.
    ImmediateBranch = 0x0D, "br-immed-retired";
    /// Unaligned load or store.
    UnalignedAccess = 0x0F, "unaligned-ldst-retired";
    /// Branch mispredicted or not predicted.
    BranchMispredict = 0x10, "br-mis-pred";
    /// Cycle count.
    CycleCount = 0x11, "cpu-cycles";
    /// Predictable branch.
    PredictableBranch = 0x12, "br-pred";
    /// Coherent linefill that missed in all other cores.
    CoherentLinefillMiss = 0x50, "coherent-linefill-miss";
    /// Coherent linefill that hit in another core.
    CoherentLinefillHit = 0x51, "coherent-linefill-hit";
    /// Instruction cache dependent stall cycle.
    ICacheStall = 0x60, "icache-stall";
    /// Data cache dependent stall cycle.
    DCacheStall = 0x61, "dcache-stall";
    /// Main TLB miss stall cycle.
    MainTlbStall = 0x62, "main-tlb-stall";
    /// STREX passed.
    StrexPassed = 0x63, "strex-passed";
    /// STREX failed.
    StrexFailed = 0x64, "strex-failed";
    /// Data eviction because of a linefill.
    DataEviction = 0x65, "data-eviction";
    /// Cycle in which the issue stage dispatches no instruction.
    IssueNoDispatch = 0x66, "issue-no-dispatch";
    /// Cycle in which the issue stage is empty.
    IssueEmpty = 0x67, "issue-empty";
    /// Instruction leaving the register renaming stage. This approximates the number of executed
    /// instructions, but includes speculative ones.
    InstructionRenamed = 0x68, "inst-renamed";
    /// Data linefill.
    DataLinefill = 0x69, "data-linefill";
    /// Data linefill that the prefetcher requested.
    PrefetchLinefill = 0x6A, "prefetch-linefill";
    /// Hit in a prefetched cache line.
    PrefetchHit = 0x6B, "prefetch-hit";
    /// Predictable function return.
    PredictableReturn = 0x6E, "br-return-pred";
    /// Main execution unit instruction.
    MainUnitInstruction = 0x70, "main-unit-inst";
    /// Second execution unit instruction.
    SecondUnitInstruction = 0x71, "second-unit-inst";
    /// Load/store instruction.
    LoadStoreInstruction = 0x72, "load-store-inst";
    /// Floating-point instruction.
    FloatingPointInstruction = 0x73, "fp-inst";
    /// NEON instruction.
    NeonInstruction = 0x74, "neon-inst";
    /// Stall because all PLD slots are full.
    PldStall = 0x80, "pld-stall";
    /// Stall because of a write to memory.
    WriteStall = 0x81, "write-stall";
    /// Stall because of a main TLB miss on the instruction side.
    ITlbMainStall = 0x82, "itlb-main-stall";
    /// Stall because of a main TLB miss on the data side.
    DTlbMainStall = 0x83, "dtlb-main-stall";
    /// Stall because of an instruction micro TLB miss.
    ITlbMicroStall = 0x84, "itlb-micro-stall";
    /// Stall because of a data micro TLB miss.
    DTlbMicroStall = 0x85, "dtlb-micro-stall";
    /// Stall because of a DMB.
    DmbStall = 0x86, "dmb-stall";
    /// Cycle in which the integer core clock is enabled.
    IntegerClock = 0x8A, "integer-clock";
    /// Cycle in which the data engine clock is enabled.
    DataEngineClock = 0x8B, "data-engine-clock";
    /// Cycle in which the NEON clock is enabled.
    NeonClock = 0x8C, "neon-clock";
    /// TLB allocation because of an instruction request.
    ITlbAllocation = 0x8D, "itlb-alloc";
    /// TLB allocation because of a data request.
    DTlbAllocation = 0x8E, "dtlb-alloc";
    /// ISB instruction.
    Isb = 0x90, "isb";
    /// DSB instruction.
    Dsb = 0x91, "dsb";
    /// DMB instruction.
    Dmb = 0x92, "dmb";
    /// External interrupt.
    ExternalInterrupt = 0x93, "ext-irq";
}

impl std::fmt::Display for PmuEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The name of a PMU event is not known.
#[derive(Debug, thiserror::Error)]
#[error("Unknown PMU event '{0}'")]
pub struct UnknownPmuEvent(String);

impl std::str::FromStr for PmuEvent {
    type Err = UnknownPmuEvent;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|event| event.name() == name)
            .ok_or_else(|| UnknownPmuEvent(name.to_string()))
    }
}

/// The value of a 32-bit counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PmuCount {
    /// The value of the counter.
    pub value: u32,
    /// Whether the counter wrapped around, at least once.
    pub overflowed: bool,
}

/// The counters of the PMU.
#[derive(Debug, Clone)]
pub struct PmuSnapshot {
    /// The cycle counter.
    pub cycles: PmuCount,
    /// The configured event counters.
    pub events: Vec<(PmuEvent, PmuCount)>,
}

/// Driver for the PMU of the Cortex-A9.
pub struct PerformanceMonitoringUnit<'a> {
    component: &'a CoresightComponent,
    interface: &'a mut dyn ArmDebugInterface,
}

impl<'a> PerformanceMonitoringUnit<'a> {
    /// Construct a PMU driver from a discovered CoreSight component.
    pub fn new(
        interface: &'a mut dyn ArmDebugInterface,
        component: &'a CoresightComponent,
    ) -> Self {
        Self {
            component,
            interface,
        }
    }

    fn write(&mut self, register: u32, value: u32) -> Result<(), ArmError> {
        self.component.write_reg(self.interface, register, value)
    }

    fn read(&mut self, register: u32) -> Result<u32, ArmError> {
        self.component.read_reg(self.interface, register)
    }

    /// The number of event counters.
    pub fn event_counters(&mut self) -> Result<usize, ArmError> {
        Ok((self.read(PMCR)? >> 11 & 0x1F) as usize)
    }

    /// Reset the counters, then count cycles and the given events.
    pub fn configure(&mut self, events: &[PmuEvent]) -> Result<(), ArmError> {
        let available = self.event_counters()?;
        if events.len() > available {
            return Err(ArmError::Other(format!(
                "{} PMU events were requested, but the PMU has only {available} event counters",
                events.len()
            )));
        }

        self.write(PMLAR, LAR_UNLOCK_KEY)?;
        self.disable()?;
        self.write(PMCR, PMCR_RESET_EVENT_COUNTERS | PMCR_RESET_CYCLE_COUNTER)?;
        self.write(PMOVSR, u32::MAX)?;

        for (register, event) in (PMXEVTYPER0..).step_by(4).zip(events) {
            self.write(register, *event as u32)?;
        }

        self.write(PMCNTENSET, CYCLE_COUNTER | ((1 << events.len()) - 1))?;
        self.write(PMCR, PMCR_ENABLE)
    }

    /// Read the counters. `events` must be those given to [`Self::configure`].
    pub fn read_results(&mut self, events: &[PmuEvent]) -> Result<PmuSnapshot, ArmError> {
        let overflows = self.read(PMOVSR)?;
        let cycles = PmuCount {
            value: self.read(PMCCNTR)?,
            overflowed: overflows & CYCLE_COUNTER != 0,
        };

        let mut counts = Vec::with_capacity(events.len());
        for (index, &event) in events.iter().enumerate() {
            let count = PmuCount {
                value: self.read(PMXEVCNTR0 + 4 * index as u32)?,
                overflowed: overflows & (1 << index) != 0,
            };
            counts.push((event, count));
        }

        Ok(PmuSnapshot {
            cycles,
            events: counts,
        })
    }

    /// Stop counting.
    pub fn disable(&mut self) -> Result<(), ArmError> {
        self.write(PMCNTENCLR, u32::MAX)?;
        self.write(PMCR, 0)
    }
}

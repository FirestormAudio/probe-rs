//! Driver for the Program Trace Macrocell (PTM), as found on the Cortex-A9.
//!
//! The PTM emits a Program Flow Trace (ARM IHI 0035). Its programmers' model is described in the
//! CoreSight PTM-A9 TRM (ARM DDI 0401C), to which the table and section numbers here refer.

use std::time::{Duration, Instant};

use crate::{
    Error,
    architecture::arm::{
        ArmDebugInterface, ArmError,
        component::{DebugComponentInterface, TraceEnabledFeatures, TraceMemoryConfig},
        memory::CoresightComponent,
    },
    memory_mapped_bitfield_register,
};

// Register offsets, Table 2.2.
const REGISTER_OFFSET_ETMTRIGGER: u32 = 0x008; // Trigger Event Register
const REGISTER_OFFSET_ETMTSSCR: u32 = 0x018; // TraceEnable Start/Stop Control Register
const REGISTER_OFFSET_ETMTEEVR: u32 = 0x020; // TraceEnable Event Register
const REGISTER_OFFSET_ETMTECR1: u32 = 0x024; // TraceEnable Control Register 1
const REGISTER_OFFSET_ETMSYNCFR: u32 = 0x1E0; // Synchronization Frequency Register
const REGISTER_OFFSET_ETMCCER: u32 = 0x1E8; // Configuration Code Extension Register
const REGISTER_OFFSET_ETMEXTINSELR: u32 = 0x1EC; // Extended External Input Selection Register
const REGISTER_OFFSET_ETMTSEVR: u32 = 0x1F8; // Timestamp Event Register
const REGISTER_OFFSET_ETMAUXCR: u32 = 0x1FC; // Auxiliary Control Register
const REGISTER_OFFSET_ETMTRACEIDR: u32 = 0x200; // CoreSight Trace ID Register
const REGISTER_OFFSET_ETMLAR: u32 = 0xFB0; // Lock Access Register

/// Unlocks the PTM when written to the Lock Access Register.
const LAR_UNLOCK_KEY: u32 = 0xC5AC_CE55;

/// Event: the hard-wired, always true resource (Table 2.26).
const EVENT_ALWAYS: u32 = 0x6F;
/// Event: NOT the always true resource.
const EVENT_NEVER: u32 = (1 << 14) | EVENT_ALWAYS;

/// ETMTECR1: the selected address ranges (none) are excluded from the trace, not included.
const ETMTECR1_EXCLUDE: u32 = 1 << 24;

const ETMCCER_TIMESTAMP_SUPPORTED: u32 = 1 << 22;
const ETMCCER_RETURN_STACK_SUPPORTED: u32 = 1 << 23;

/// Bytes of trace between synchronization packets. This is the reset value.
const DEFAULT_SYNC_INTERVAL: u32 = 0x400;

const PROGRAMMING_TIMEOUT: Duration = Duration::from_millis(100);

/// The Program Trace Macrocell (PTM).
///
/// Provides instruction-level execution trace for ARMv7-A/R cores.
pub struct ProgramTraceMacrocell<'a> {
    component: &'a CoresightComponent,
    interface: &'a mut dyn ArmDebugInterface,
}

impl<'a> ProgramTraceMacrocell<'a> {
    /// Construct a PTM driver from a discovered CoreSight component.
    pub fn new(
        interface: &'a mut dyn ArmDebugInterface,
        component: &'a CoresightComponent,
    ) -> Self {
        Self {
            component,
            interface,
        }
    }

    /// Unlock the PTM for programming by writing the CoreSight lock access key.
    ///
    /// Must be called before any other configuration register writes.
    pub fn unlock(&mut self) -> Result<(), ArmError> {
        self.component
            .write_reg(self.interface, REGISTER_OFFSET_ETMLAR, LAR_UNLOCK_KEY)
    }

    /// Set the Programming bit, which stops the trace and allows changing the configuration.
    pub fn enter_programming_mode(&mut self) -> Result<(), ArmError> {
        self.set_programming_mode(true)
    }

    /// Clear the Programming bit to start tracing.
    pub fn exit_programming_mode(&mut self) -> Result<(), ArmError> {
        self.set_programming_mode(false)
    }

    /// The Programming bit must be changed on its own, and takes effect only once the status
    /// register shows it ("Using the Programming bit").
    fn set_programming_mode(&mut self, enable: bool) -> Result<(), ArmError> {
        let mut cr = EtmCr::load(self.component, self.interface)?;
        cr.set_prog_bit(enable);
        cr.store(self.component, self.interface)?;

        let start = Instant::now();
        while self.is_programming()? != enable {
            if start.elapsed() >= PROGRAMMING_TIMEOUT {
                return Err(ArmError::Timeout);
            }
        }
        Ok(())
    }

    /// Program the PTM synchronization interval.
    ///
    /// Short ETF snapshots are hard to decode unless the stream contains a periodic A-Sync
    /// followed by I-Sync. A small interval trades bandwidth for a much higher chance that
    /// a bounded circular-buffer capture starts at a synchronization point.
    pub fn set_sync_interval(&mut self, interval: u32) -> Result<(), ArmError> {
        self.component
            .write_reg(self.interface, REGISTER_OFFSET_ETMSYNCFR, interval & 0x0fff)
    }

    /// Trace everything, unconditionally ("Tracing all instructions").
    ///
    /// Events left over from an earlier session are turned off.
    pub fn configure_trace_enable(&mut self) -> Result<(), ArmError> {
        for (register, value) in [
            (REGISTER_OFFSET_ETMTRIGGER, EVENT_NEVER),
            (REGISTER_OFFSET_ETMTSSCR, 0),
            (REGISTER_OFFSET_ETMTEEVR, EVENT_ALWAYS),
            (REGISTER_OFFSET_ETMTECR1, ETMTECR1_EXCLUDE),
            (REGISTER_OFFSET_ETMEXTINSELR, 0),
            (REGISTER_OFFSET_ETMTSEVR, EVENT_NEVER),
            (REGISTER_OFFSET_ETMAUXCR, 0),
        ] {
            self.component.write_reg(self.interface, register, value)?;
        }
        Ok(())
    }

    /// Configure and start tracing.
    ///
    /// The `trace_id` must be unique across all trace sources on the ATB bus, and in 0x01..=0x6F.
    ///
    /// Returns which of the optional features in `config` the PTM supports, and were enabled.
    pub fn enable(
        &mut self,
        trace_id: u8,
        config: TraceMemoryConfig,
    ) -> Result<TraceEnabledFeatures, Error> {
        self.unlock()?;

        // The PTM must be powered before the Programming bit takes effect.
        let mut cr = EtmCr::load(self.component, self.interface)?;
        cr.set_power_down(false);
        cr.store(self.component, self.interface)?;

        self.enter_programming_mode()?;

        self.component.write_reg(
            self.interface,
            REGISTER_OFFSET_ETMTRACEIDR,
            u32::from(trace_id & 0x7F),
        )?;
        self.set_sync_interval(DEFAULT_SYNC_INTERVAL)?;
        self.configure_trace_enable()?;

        let capabilities = self.configuration_code_extension()?;
        let features = TraceEnabledFeatures {
            timestamps: config.timestamps && capabilities & ETMCCER_TIMESTAMP_SUPPORTED != 0,
            return_stack: config.return_stack && capabilities & ETMCCER_RETURN_STACK_SUPPORTED != 0,
            branch_broadcast: config.branch_broadcast,
        };

        let mut cr = EtmCr::load(self.component, self.interface)?;
        cr.set_debug_request(false);
        cr.set_branch_output(features.branch_broadcast);
        cr.set_cycle_accurate(false);
        cr.set_context_id_size(0);
        cr.set_timestamps(features.timestamps);
        cr.set_return_stack(features.return_stack);
        cr.store(self.component, self.interface)?;

        self.exit_programming_mode()?;

        Ok(features)
    }

    /// Stop tracing and power the PTM down.
    pub fn disable(&mut self) -> Result<(), Error> {
        self.unlock()?;
        self.enter_programming_mode()?;
        let mut cr = EtmCr::load(self.component, self.interface)?;
        cr.set_power_down(true);
        cr.store(self.component, self.interface)?;
        Ok(())
    }

    /// Whether the PTM is in programming mode, so not tracing.
    pub fn is_programming(&mut self) -> Result<bool, ArmError> {
        let sr = EtmSr::load(self.component, self.interface)?;
        Ok(sr.prog_bit())
    }

    /// Read the Configuration Code Extension Register to identify optional PTM features.
    pub fn configuration_code_extension(&mut self) -> Result<u32, ArmError> {
        self.component
            .read_reg(self.interface, REGISTER_OFFSET_ETMCCER)
    }
}

memory_mapped_bitfield_register! {
    /// Main Control Register, Table 2.3.
    pub struct EtmCr(u32);
    0x000, "ETMCR",
    impl From;

    /// The PTM is powered down.
    pub power_down, set_power_down: 0;
    /// Branch broadcast: output an address for direct branches too.
    pub branch_output, set_branch_output: 8;
    /// Halt the core on the trigger event.
    pub debug_request, set_debug_request: 9;
    /// Programming mode: not tracing, the configuration may be changed.
    pub prog_bit, set_prog_bit: 10;
    /// Include cycle counts.
    pub cycle_accurate, set_cycle_accurate: 12;
    /// Context ID size: none, 1, 2 or 4 bytes.
    pub u8, context_id_size, set_context_id_size: 15, 14;
    /// Include timestamps.
    pub timestamps, set_timestamps: 28;
    /// Omit the address of returns that a return stack predicts.
    pub return_stack, set_return_stack: 29;
}

impl DebugComponentInterface for EtmCr {}

memory_mapped_bitfield_register! {
    /// Status Register.
    pub struct EtmSr(u32);
    0x010, "ETMSR",
    impl From;

    /// The effective state of the Programming bit.
    pub prog_bit, _: 1;
}

impl DebugComponentInterface for EtmSr {}

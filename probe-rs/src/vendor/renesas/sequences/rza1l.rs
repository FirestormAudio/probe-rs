//! Debug sequences for the Renesas RZ/A1L group (R7S721010, R7S721020 and R7S721030).
//!
//! "HM" is the hardware manual, R01UH0437EJ0700.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use probe_rs_target::{CoreAccessOptions, CoreType};

use crate::{
    MemoryInterface,
    architecture::arm::{
        ArmDebugInterface, ArmError,
        component::{TraceFunnel, TraceSink, find_component},
        core::{
            armv7ar::{
                CP15_BPIALL, CP15_DSB, CP15_ICIALLU, CP15_ISB, execute_instruction, request_halt,
                set_instruction_input, wait_for_core_halted,
            },
            armv7ar_debug_regs::{Dbgdscr, Dbgdtrtx, Dbgvcr},
            instructions::aarch32::{build_mcr, build_mrc, build_msr},
            registers::cortex_m::{PC, XPSR},
        },
        memory::{ArmMemoryInterface, CoresightComponent, PeripheralType},
        sequences::{ArmDebugSequence, ArmDebugSequenceError, DefaultArmSequence},
    },
    config::MemoryApExt,
    core::memory_mapped_registers::MemoryMappedRegister,
};

/// System Control Register 3, an 8-bit register that write-enables the data retention RAM, the
/// first 128 KiB of the on-chip RAM (HM 42.2, Table 40.2).
const SYSCR3: u32 = 0xFCFE_0408;
/// Write-enables all four pages.
const SYSCR3_ALL_PAGES: u32 = 0x0F;

/// Interrupt controller: distributor control register, ICDDCR.
const ICDDCR: u64 = 0xE820_1000;
/// Interrupt controller: CPU interface control register, ICCICR.
const ICCICR: u64 = 0xE820_2000;

/// SCTLR bits that are set by running firmware, and clear after a reset into ARM state with low
/// vectors: MMU, data cache, branch prediction, instruction cache, high vectors, Thumb exceptions.
const SCTLR_CLEAR: u32 = 1 << 0 | 1 << 2 | 1 << 11 | 1 << 12 | 1 << 13 | 1 << 30;

/// CPSR for ARM state with exceptions masked, without the mode.
const CPSR_MASKED: u32 = 0x1C0;
const MODE_SYS: u32 = 0x1F;

/// Debug sequences for the RZ/A1L group.
#[derive(Debug)]
pub struct RZA1L {
    /// The core is to be halted after the next reset. The reset catch in DBGVCR does not tell,
    /// because it can be left over from an earlier session.
    halt_after_reset: AtomicBool,
}

impl RZA1L {
    /// Create a debug sequence handle for any RZ/A1L group device.
    pub fn create() -> Arc<Self> {
        Arc::new(Self {
            halt_after_reset: AtomicBool::new(false),
        })
    }
}

/// Executes instructions on the halted core. This clobbers r0 and r1.
struct HaltedCore<'a> {
    memory: &'a mut dyn ArmMemoryInterface,
    debug_base: u64,
}

impl<'a> HaltedCore<'a> {
    fn new(memory: &'a mut dyn ArmMemoryInterface, debug_base: u64) -> Result<Self, ArmError> {
        let mut core = Self { memory, debug_base };
        core.enable_instruction_transfer(true)?;
        Ok(core)
    }

    /// The core must not leave Debug state while this is enabled.
    fn enable_instruction_transfer(&mut self, enable: bool) -> Result<(), ArmError> {
        let address = Dbgdscr::get_mmio_address_from_base(self.debug_base)?;
        let mut dbgdscr = Dbgdscr(self.memory.read_word_32(address)?);
        dbgdscr.set_itren(enable);
        self.memory.write_word_32(address, dbgdscr.into())
    }

    fn execute(&mut self, instruction: u32) -> Result<(), ArmError> {
        execute_instruction(self.memory, self.debug_base, instruction)?;
        Ok(())
    }

    fn set_register(&mut self, register: u16, value: u32) -> Result<(), ArmError> {
        set_instruction_input(self.memory, self.debug_base, value)?;
        self.execute(build_mrc(14, 0, register, 0, 5, 0))
    }

    /// Clean and invalidate the L1 data cache, so that no line of the old firmware is written back
    /// over a new image.
    fn clean_data_cache(&mut self) -> Result<(), ArmError> {
        const DCCISW: u32 = build_mcr(15, 0, 0, 7, 14, 2);

        // 32 KiB, 4 ways of 256 lines with 32 bytes.
        for way in 0..4 {
            for set in 0..256 {
                self.set_register(0, way << 30 | set << 5)?;
                self.execute(DCCISW)?;
            }
        }
        self.execute(CP15_DSB)
    }

    /// Turn off the MMU and the L1 caches, and make exceptions use the ARM vector table at VBAR.
    fn reset_system_control(&mut self) -> Result<(), ArmError> {
        // MRC p15, 0, r0, c1, c0, 0, then r0 to DBGDTRTX
        self.execute(build_mrc(15, 0, 0, 1, 0, 0))?;
        self.execute(build_mcr(14, 0, 0, 0, 5, 0))?;
        let address = Dbgdtrtx::get_mmio_address_from_base(self.debug_base)?;
        let sctlr = self.memory.read_word_32(address)?;

        self.set_register(0, sctlr & !SCTLR_CLEAR)?;
        for instruction in [
            build_mcr(15, 0, 0, 1, 0, 0),
            CP15_DSB,
            CP15_ISB,
            CP15_ICIALLU,
            CP15_BPIALL,
            CP15_DSB,
            CP15_ISB,
        ] {
            self.execute(instruction)?;
        }
        Ok(())
    }

    /// Point the return state of every exception mode to `entry`, in place of what the old firmware
    /// left there. The core is then in System mode.
    fn reset_banked_registers(&mut self, entry: u32) -> Result<(), ArmError> {
        const MOV_LR_R0: u32 = 0xE1A0_E000;
        const MSR_SPSR_FSXC_R0: u32 = 0xE16F_F000;
        /// FIQ, IRQ, Supervisor, Abort and Undefined mode.
        const EXCEPTION_MODES: [u32; 5] = [0x11, 0x12, 0x13, 0x17, 0x1B];

        for mode in EXCEPTION_MODES {
            self.set_mode(mode)?;
            self.set_register(0, entry)?;
            self.execute(MOV_LR_R0)?;
            self.set_register(0, CPSR_MASKED | MODE_SYS)?;
            self.execute(MSR_SPSR_FSXC_R0)?;
        }
        self.set_mode(MODE_SYS)
    }

    /// Other instructions that change the mode, like `MSR CPSR_c` and `CPS`, are UNPREDICTABLE in
    /// Debug state (ARM DDI 0406C, C5.3).
    fn set_mode(&mut self, mode: u32) -> Result<(), ArmError> {
        self.set_register(0, CPSR_MASKED | mode)?;
        self.execute(build_msr(0))?;
        self.execute(CP15_ISB)
    }

    fn enable_retention_ram_writes(&mut self) -> Result<(), ArmError> {
        const STRB_R1_R0: u32 = 0xE5C0_1000;
        const LDRB_R1_R0: u32 = 0xE5D0_1000;

        self.set_register(0, SYSCR3)?;
        self.set_register(1, SYSCR3_ALL_PAGES)?;
        self.execute(STRB_R1_R0)?;
        // The write takes effect once the register was read back (HM 42.4.1).
        self.execute(LDRB_R1_R0)?;
        self.execute(CP15_DSB)
    }
}

fn required(debug_base: Option<u64>) -> Result<u64, ArmError> {
    debug_base.ok_or_else(|| ArmDebugSequenceError::DebugBaseNotSpecified.into())
}

impl ArmDebugSequence for RZA1L {
    fn reset_catch_set(
        &self,
        core: &mut dyn ArmMemoryInterface,
        core_type: CoreType,
        debug_base: Option<u64>,
    ) -> Result<(), ArmError> {
        self.halt_after_reset.store(true, Ordering::Relaxed);
        DefaultArmSequence(()).reset_catch_set(core, core_type, debug_base)
    }

    /// For reset and halt, halts the core where it is, without a reset.
    /// [`Self::reset_catch_clear`] then undoes what matters of the state that the firmware set up.
    ///
    /// The chip can not be reset through the debug interface: it ignores the warm reset request in
    /// DBGPRCR.
    fn reset_system(
        &self,
        interface: &mut dyn ArmMemoryInterface,
        _core_type: CoreType,
        debug_base: Option<u64>,
    ) -> Result<(), ArmError> {
        if !self.halt_after_reset.load(Ordering::Relaxed) {
            return Err(ArmError::NotImplemented(
                "a reset of the RZ/A1L through the debug interface",
            ));
        }

        let base = required(debug_base)?;
        request_halt(interface, base)?;
        wait_for_core_halted(interface, base, Duration::from_millis(100))
    }

    /// Prepares the halted core for the download of an image to RAM.
    fn reset_catch_clear(
        &self,
        core: &mut dyn ArmMemoryInterface,
        core_type: CoreType,
        debug_base: Option<u64>,
    ) -> Result<(), ArmError> {
        self.halt_after_reset.store(false, Ordering::Relaxed);
        let base = required(debug_base)?;

        // Leave the DMA controller alone: writing its registers while its clock is stopped keeps
        // the firmware from booting.
        let mut halted = HaltedCore::new(core, base)?;
        halted.enable_retention_ram_writes()?;
        halted.clean_data_cache()?;
        halted.reset_system_control()?;
        halted.enable_instruction_transfer(false)?;

        DefaultArmSequence(()).reset_catch_clear(core, core_type, debug_base)
    }

    fn prepare_running_on_ram(
        &self,
        session: &mut crate::Session,
        vector_table_addr: u64,
        core_id: usize,
    ) -> Result<(), crate::Error> {
        let entry = crate::memory::valid_32bit_address(vector_table_addr)?;

        let mut core = session.core(core_id)?;
        core.write_core_reg(XPSR.id, CPSR_MASKED | MODE_SYS)?;
        core.write_core_reg(PC.id, entry)?;

        // The core was not reset, and neither was the interrupt controller. FIQs can not be masked
        // if the core is configured for non-maskable FIQs, so stop them at the source. The L2 cache
        // must not be invalidated here, it may hold a part of the image.
        core.write_word_32(ICDDCR, 0)?;
        core.write_word_32(ICCICR, 0)?;
        drop(core);

        let core = &session.target().cores[core_id];
        let CoreAccessOptions::Arm(options) = &core.core_access_options else {
            unreachable!("This should never happen. Please file a bug if it does.");
        };
        let base = required(options.debug_base)?;
        let ap = core.memory_ap().ok_or(ArmError::NoArmTarget)?;

        let mut memory = session.get_arm_interface()?.memory_interface(&ap)?;
        let mut halted = HaltedCore::new(&mut *memory, base)?;
        halted.reset_system_control()?;
        halted.reset_banked_registers(entry)?;
        halted.enable_instruction_transfer(false)?;

        Ok(())
    }

    /// Enables only the funnel port of the PTM. A flush of the trace memory waits for all enabled
    /// ports, so it never completes if one has no trace source.
    fn trace_start(
        &self,
        interface: &mut dyn ArmDebugInterface,
        components: &[CoresightComponent],
        _sink: &TraceSink,
    ) -> Result<(), ArmError> {
        const PTM_PORT: u8 = 1 << 0;

        let funnel = find_component(components, PeripheralType::TraceFunnel)?;
        let mut funnel = TraceFunnel::new(interface, funnel);
        funnel.unlock()?;
        funnel.enable_port(PTM_PORT)
    }

    /// Turns off the vector catches for undefined instructions and supervisor calls.
    ///
    /// They are on by default, but firmware for this chip takes both exceptions while it boots, for
    /// example to enable the FPU on its first use. The core would halt there and never continue.
    /// Consequently, semihosting does not work.
    fn prepare_core_resume(
        &self,
        core: &mut dyn ArmMemoryInterface,
        debug_base: u64,
    ) -> Result<(), ArmError> {
        let address = Dbgvcr::get_mmio_address_from_base(debug_base)?;
        let mut dbgvcr = Dbgvcr(core.read_word_32(address)?);
        if dbgvcr.su() || dbgvcr.ss() {
            dbgvcr.set_su(false);
            dbgvcr.set_ss(false);
            core.write_word_32(address, dbgvcr.into())?;
        }
        Ok(())
    }
}

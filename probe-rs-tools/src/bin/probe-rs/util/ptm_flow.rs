//! Reconstructs the executed instructions from the trace of a Program Trace Macrocell.
//!
//! The trace has only the outcome of each waypoint, an instruction that can change the program flow.
//! The instructions in between, and the targets of direct branches, come from the ELF file.

use anyhow::Context as _;
use object::{Object as _, ObjectSegment as _};
use probe_rs::architecture::arm::component::ptm_decoder::{ISyncReason, Isa, PtmPacket};

/// The most instructions that are assumed to be between two waypoints.
const MAX_WAYPOINT_DISTANCE: usize = 0x10000;

/// The loadable segments of an ELF file.
pub struct ElfImage {
    segments: Vec<(u32, Vec<u8>)>,
}

impl ElfImage {
    pub fn parse(elf: &[u8]) -> anyhow::Result<Self> {
        let elf = object::File::parse(elf).context("Failed to parse the ELF file")?;
        let mut segments = Vec::new();
        for segment in elf.segments() {
            segments.push((segment.address() as u32, segment.data()?.to_vec()));
        }
        Ok(Self { segments })
    }

    /// Up to `len` bytes at `address`.
    pub fn read(&self, address: u32, len: usize) -> Option<&[u8]> {
        self.segments.iter().find_map(|(start, data)| {
            let data = data.get(address.checked_sub(*start)? as usize..)?;
            (!data.is_empty()).then(|| &data[..len.min(data.len())])
        })
    }

    fn read_u16(&self, address: u32) -> Option<u32> {
        let bytes = self.read(address, 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(bytes).into())
    }

    fn read_u32(&self, address: u32) -> Option<u32> {
        let bytes = self.read(address, 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    }
}

/// An address and the instruction set of the code there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location {
    pub address: u32,
    pub isa: Isa,
}

/// What an instruction does to the program flow, if it passes its condition code check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// Not a waypoint.
    Next,
    /// A waypoint that is not a branch: ISB.
    Barrier,
    Direct {
        target: Location,
        link: bool,
    },
    Indirect {
        link: bool,
        is_return: bool,
    },
}

/// Decode the instruction at `location` into its size and effect.
///
/// The opcode masks are those of OpenCSD, `trc_idec_arminst.cpp`.
fn decode(image: &ElfImage, location: Location) -> Option<(u32, Flow)> {
    let address = location.address;
    match location.isa {
        Isa::Arm => Some((4, decode_arm(address, image.read_u32(address)?))),
        Isa::Thumb => {
            let first = image.read_u16(address)?;
            if first < 0xE800 {
                Some((2, decode_thumb16(address, first)))
            } else {
                let opcode = first << 16 | image.read_u16(address + 2)?;
                Some((4, decode_thumb32(address, opcode)))
            }
        }
        Isa::Jazelle => None,
    }
}

/// Sign extend the low `bits` of `value`.
fn sign_extend(value: u32, bits: u32) -> u32 {
    ((value << (32 - bits)) as i32 >> (32 - bits)) as u32
}

fn decode_arm(address: u32, opcode: u32) -> Flow {
    let matches = |mask: u32, value: u32| opcode & mask == value;
    let direct = |offset: u32, isa, link| Flow::Direct {
        target: Location {
            address: address.wrapping_add(8).wrapping_add(offset),
            isa,
        },
        link,
    };
    let indirect = |link, is_return| Flow::Indirect { link, is_return };
    let offset = sign_extend(opcode << 2, 26);

    if matches(0xF000_0000, 0xF000_0000) {
        return if matches(0xFE00_0000, 0xFA00_0000) {
            // BLX (immediate), bit 24 is a halfword offset
            direct(offset | opcode >> 23 & 0b10, Isa::Thumb, true)
        } else if matches(0xFE50_0000, 0xF810_0000) {
            // RFE
            indirect(false, true)
        } else if matches(0xFFFF_FFF0, 0xF57F_F060) {
            Flow::Barrier
        } else {
            Flow::Next
        };
    }

    if matches(0x0E00_0000, 0x0A00_0000) {
        // B, BL
        direct(offset, Isa::Arm, matches(1 << 24, 1 << 24))
    } else if matches(0x0FFF_0FFF, 0x0E07_0F95) {
        // ISB as a CP15 operation
        Flow::Barrier
    } else if matches(0x0FF0_00D0, 0x0120_0010) {
        // BX, BLX (register)
        indirect(matches(0x20, 0x20), matches(0x2F, 0x0E))
    } else if matches(0x0FF0_00F0, 0x0120_0020) {
        // BXJ
        indirect(false, false)
    } else if matches(0x0E10_8000, 0x0810_8000) {
        // LDM with the PC. With a base of SP it is a return, also from an exception.
        indirect(false, matches(0x000F_0000, 0x000D_0000))
    } else if matches(0x0E50_F000, 0x0410_F000) {
        // LDR PC, immediate
        indirect(false, matches(0x000F_0000, 0x000D_0000))
    } else if matches(0x0E50_F010, 0x0610_F000) {
        // LDR PC, register
        indirect(false, false)
    } else if matches(0x0F90_0080, 0x0100_0000)
        || matches(0x0F90_00F0, 0x0180_0090)
        || matches(0x0FB0_F000, 0x0320_F000)
        || matches(0x0F90_F000, 0x0310_F000)
    {
        // Miscellaneous instructions, synchronization primitives, MSR, and TST, TEQ, CMP and CMN
        Flow::Next
    } else if matches(0x0E00_F000, 0x0200_F000) {
        // Data processing with an immediate. SUBS PC, LR returns from an exception.
        indirect(false, matches(0x001F_0000, 0x001E_0000))
    } else if matches(0x0E00_F090, 0x0000_F090) || matches(0x0F90_F000, 0x0110_F000) {
        // Multiplies and extra loads, and TST, TEQ, CMP and CMN with a register
        Flow::Next
    } else if matches(0x0E00_F000, 0x0000_F000) {
        // Data processing with a register. MOV(S) PC, LR is a return.
        indirect(false, matches(0x01E0_0FFF, 0x01A0_000E))
    } else {
        Flow::Next
    }
}

fn decode_thumb16(address: u32, opcode: u32) -> Flow {
    let matches = |mask: u32, value: u32| opcode & mask == value;
    let direct = |offset: u32| Flow::Direct {
        target: Location {
            address: address.wrapping_add(4).wrapping_add(offset),
            isa: Isa::Thumb,
        },
        link: false,
    };

    if matches(0xF000, 0xD000) && !matches(0x0E00, 0x0E00) {
        // B<c>
        direct(sign_extend(opcode << 1, 9))
    } else if matches(0xF800, 0xE000) {
        // B
        direct(sign_extend(opcode << 1, 12))
    } else if matches(0xF500, 0xB100) {
        // CBZ, CBNZ
        direct(opcode >> 3 & 0x40 | opcode >> 2 & 0x3E)
    } else if matches(0xFF00, 0x4700) {
        // BX, BLX (register)
        Flow::Indirect {
            link: matches(0x80, 0x80),
            is_return: matches(0xF8, 0x70),
        }
    } else if matches(0xFF00, 0xBD00) {
        // POP {..., PC}
        Flow::Indirect {
            link: false,
            is_return: true,
        }
    } else if matches(0xFD87, 0x4487) {
        // ADD PC, register and MOV PC, register
        Flow::Indirect {
            link: false,
            is_return: opcode == 0x46F7,
        }
    } else {
        Flow::Next
    }
}

fn decode_thumb32(address: u32, opcode: u32) -> Flow {
    let matches = |mask: u32, value: u32| opcode & mask == value;
    let bit = |n: u32| opcode >> n & 1;
    let pc = address.wrapping_add(4);

    let low = opcode & 0x7FF;
    let high = opcode >> 16 & 0x3FF;
    // The offset of BL, BLX and the unconditional B
    let long_offset = || {
        let sign = bit(26);
        let i1 = !(bit(13) ^ sign) & 1;
        let i2 = !(bit(11) ^ sign) & 1;
        sign_extend(sign << 24 | i1 << 23 | i2 << 22 | high << 12 | low << 1, 25)
    };
    let direct = |base: u32, offset: u32, isa, link| Flow::Direct {
        target: Location {
            address: base.wrapping_add(offset),
            isa,
        },
        link,
    };
    let indirect = |is_return| Flow::Indirect {
        link: false,
        is_return,
    };

    if matches(0xFFFF_FFF0, 0xF3BF_8F60) || matches(0xFFFF_0FFF, 0xEE07_0F95) {
        Flow::Barrier
    } else if matches(0xF800_D000, 0xF000_8000) && !matches(0x0380_0000, 0x0380_0000) {
        // B<c>
        let offset = bit(26) << 20 | bit(11) << 19 | bit(13) << 18 | (high & 0x3F) << 12 | low << 1;
        direct(pc, sign_extend(offset, 21), Isa::Thumb, false)
    } else if matches(0xF800_9000, 0xF000_9000) {
        // B, BL
        direct(pc, long_offset(), Isa::Thumb, bit(14) != 0)
    } else if matches(0xF800_D001, 0xF000_C000) {
        // BLX (immediate)
        direct(pc & !0b11, long_offset(), Isa::Arm, true)
    } else if matches(0xFFF0_D000, 0xF3C0_8000)
        || matches(0xFFF0_FFE0, 0xE8D0_F000)
        || matches(0xFFF0_F000, 0xF8D0_F000)
        || matches(0xFF7F_F000, 0xF85F_F000)
        || matches(0xFFF0_FFC0, 0xF850_F000)
    {
        // BXJ, TBB, TBH and LDR PC
        indirect(false)
    } else if matches(0xFFD0_0000, 0xE810_0000)
        || matches(0xFFD0_0000, 0xE990_0000)
        || matches(0xFFF0_D000, 0xF3D0_8000)
    {
        // RFE, and SUBS PC, LR
        indirect(true)
    } else if matches(0xFFF0_F800, 0xF850_F800) || matches(0xFE50_8000, 0xE810_8000) {
        // LDR PC with writeback, and LDM with the PC. With a base of SP they are returns.
        indirect(matches(0x000F_0000, 0x000D_0000))
    } else {
        Flow::Next
    }
}

/// The call stack at a point in the trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallstackSample {
    /// The number of instructions that were executed before.
    pub instruction: u64,
    /// The return addresses, starting with the outermost function that was entered in the trace.
    pub callers: Vec<u32>,
    /// The executed instruction.
    pub address: u32,
}

/// Follows the program flow through the trace.
pub struct FlowReconstructor<'a> {
    image: &'a ElfImage,
    /// The next instruction. `None` if unknown, until the trace has an address again.
    next: Option<Location>,
    /// Return addresses of the calls and exceptions in the trace.
    callers: Vec<u32>,
    instructions: u64,
    /// Sample the call stack each time this many instructions were executed.
    sample_interval: Option<u64>,
    samples: Vec<CallstackSample>,
}

impl<'a> FlowReconstructor<'a> {
    pub fn new(image: &'a ElfImage, sample_interval: Option<u64>) -> Self {
        Self {
            image,
            next: None,
            callers: Vec::new(),
            instructions: 0,
            sample_interval,
            samples: Vec::new(),
        }
    }

    pub fn into_samples(self) -> Vec<CallstackSample> {
        self.samples
    }

    /// Forget the current location, because a part of the trace is missing.
    pub fn lose_sync(&mut self) {
        self.next = None;
        self.callers.clear();
    }

    /// Process a packet, and append the instructions that it proves were executed.
    pub fn process(&mut self, packet: &PtmPacket, executed: &mut Vec<Location>) {
        match *packet {
            PtmPacket::ISync {
                address,
                isa,
                reason,
                ..
            } => {
                let next = Some(Location { address, isa });
                if reason != ISyncReason::Periodic || self.next != next {
                    self.callers.clear();
                }
                self.next = next;
            }
            PtmPacket::Branch {
                address,
                isa,
                exception,
            } => {
                let target = Location { address, isa };
                if exception.is_some() {
                    match self.next {
                        Some(interrupted) => self.callers.push(interrupted.address),
                        None => self.callers.clear(),
                    }
                } else {
                    self.run_to_waypoint(true, Some(target), executed);
                }
                self.next = Some(target);
            }
            PtmPacket::Atom { .. } => {
                for atom in packet.atoms() {
                    self.run_to_waypoint(atom == 'E', None, executed);
                }
            }
            PtmPacket::WaypointUpdate { address, .. } => self.run_to_address(address, executed),
            PtmPacket::Unknown { .. } => self.lose_sync(),
            PtmPacket::Sync
            | PtmPacket::Trigger
            | PtmPacket::ExceptionReturn
            | PtmPacket::Timestamp { .. } => {}
        }
    }

    /// Execute up to and including the next waypoint. `target` is its destination, if the trace
    /// has it.
    fn run_to_waypoint(
        &mut self,
        taken: bool,
        target: Option<Location>,
        executed: &mut Vec<Location>,
    ) {
        let Some((path, following, flow)) = self.walk(|_, flow| flow != Flow::Next) else {
            self.lose_sync();
            return;
        };
        self.record(&path, executed);
        self.next = Some(following);
        if !taken {
            return;
        }

        match flow {
            Flow::Next | Flow::Barrier => {}
            Flow::Direct { target, link } => {
                if link {
                    self.callers.push(following.address);
                }
                self.next = Some(target);
            }
            Flow::Indirect { link, is_return } => {
                self.next = target;
                if link {
                    self.callers.push(following.address);
                } else if let Some(depth) = target.and_then(|target| {
                    self.callers
                        .iter()
                        .rposition(|&caller| caller == target.address)
                }) {
                    self.callers.truncate(depth);
                } else if is_return {
                    // This returns from a call that is not in the trace, or to another thread.
                    self.callers.clear();
                }
            }
        }
    }

    /// Execute up to and including the instruction at `address`.
    fn run_to_address(&mut self, address: u32, executed: &mut Vec<Location>) {
        let walk = self.walk(|location, flow| location.address == address || flow != Flow::Next);
        match walk {
            Some((path, following, _)) if path.last().is_some_and(|l| l.address == address) => {
                self.record(&path, executed);
                self.next = Some(following);
            }
            _ => self.lose_sync(),
        }
    }

    /// Follow the code from the current location up to and including the first instruction that
    /// `is_end` accepts. Returns the instructions, the location that follows, and the effect of the
    /// last instruction.
    fn walk(
        &self,
        is_end: impl Fn(Location, Flow) -> bool,
    ) -> Option<(Vec<Location>, Location, Flow)> {
        let mut location = self.next?;
        let mut path = Vec::new();
        while path.len() < MAX_WAYPOINT_DISTANCE {
            let (size, flow) = decode(self.image, location)?;
            path.push(location);
            let end = is_end(location, flow);
            location.address = location.address.wrapping_add(size);
            if end {
                return Some((path, location, flow));
            }
        }
        None
    }

    fn record(&mut self, path: &[Location], executed: &mut Vec<Location>) {
        for location in path {
            if self
                .sample_interval
                .is_some_and(|interval| self.instructions.is_multiple_of(interval))
            {
                self.samples.push(CallstackSample {
                    instruction: self.instructions,
                    callers: self.callers.clone(),
                    address: location.address,
                });
            }
            self.instructions += 1;
        }
        executed.extend_from_slice(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u32 = 0x2000_0000;

    fn arm_image(code: &[u32]) -> ElfImage {
        let data = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        ElfImage {
            segments: vec![(BASE, data)],
        }
    }

    fn isync(offset: u32) -> PtmPacket {
        PtmPacket::ISync {
            address: BASE + offset,
            isa: Isa::Arm,
            reason: ISyncReason::TraceEnabled,
            non_secure: false,
        }
    }

    fn branch(offset: u32, exception: Option<u16>) -> PtmPacket {
        PtmPacket::Branch {
            address: BASE + offset,
            isa: Isa::Arm,
            exception,
        }
    }

    fn atoms(outcomes: &str) -> PtmPacket {
        let executed = outcomes
            .chars()
            .enumerate()
            .fold(0, |bits, (n, atom)| bits | u8::from(atom == 'E') << n);
        PtmPacket::Atom {
            executed,
            count: outcomes.len() as u8,
        }
    }

    /// Returns the offsets of the executed instructions, and the final state.
    fn run<'a>(image: &'a ElfImage, packets: &[PtmPacket]) -> (Vec<u32>, FlowReconstructor<'a>) {
        let mut flow = FlowReconstructor::new(image, Some(1));
        let mut executed = Vec::new();
        for packet in packets {
            flow.process(packet, &mut executed);
        }
        let offsets = executed.iter().map(|l| l.address - BASE).collect();
        (offsets, flow)
    }

    const NOP: u32 = 0xE320_F000;
    const BX_LR: u32 = 0xE12F_FF1E;

    /// ```text
    /// 00  nop
    /// 04  bl 0x14
    /// 08  nop
    /// 0c  bne 0x00
    /// 10  b 0x10
    /// 14  nop
    /// 18  nop
    /// 1c  bx lr
    /// ```
    fn call() -> ElfImage {
        arm_image(&[
            NOP,
            0xEB00_0002,
            NOP,
            0x1AFF_FFFB,
            0xEAFF_FFFE,
            NOP,
            NOP,
            BX_LR,
        ])
    }

    #[test]
    fn an_atom_covers_all_instructions_up_to_a_waypoint() {
        let image = call();
        let (executed, flow) = run(
            &image,
            &[isync(0), atoms("E"), branch(0x08, None), atoms("NE")],
        );
        assert_eq!(executed, [0x00, 0x04, 0x14, 0x18, 0x1C, 0x08, 0x0C, 0x10]);
        assert_eq!(flow.next.unwrap().address, BASE + 0x10);

        let depths: Vec<_> = flow.samples.iter().map(|s| s.callers.len()).collect();
        assert_eq!(depths, [0, 0, 1, 1, 1, 0, 0, 0]);
        assert_eq!(flow.samples[2].callers, [BASE + 0x08]);
    }

    #[test]
    fn an_exception_interrupts_after_the_waypoint_update() {
        let image = call();
        let packets = [
            isync(0),
            atoms("E"),
            PtmPacket::WaypointUpdate {
                address: BASE + 0x14,
                isa: Isa::Arm,
            },
            // Handled by the instructions at 0x08, up to the untaken branch
            branch(0x08, Some(14)),
            atoms("N"),
        ];
        let (executed, flow) = run(&image, &packets);
        assert_eq!(executed, [0x00, 0x04, 0x14, 0x08, 0x0C]);
        assert_eq!(flow.callers, [BASE + 0x08, BASE + 0x18]);
    }

    #[test]
    fn nothing_is_executed_without_a_known_location() {
        let image = call();
        let packets = [
            atoms("E"),
            isync(0),
            PtmPacket::Unknown { header: 0x70 },
            atoms("E"),
            // Outside of the image
            isync(0x1000),
            atoms("E"),
        ];
        assert_eq!(run(&image, &packets).0, [0; 0]);
    }

    fn target(flow: Flow) -> Option<(u32, Isa, bool)> {
        match flow {
            Flow::Direct { target, link } => Some((target.address, target.isa, link)),
            _ => None,
        }
    }

    // The expected values are from the assembler and disassembler of LLVM.
    #[test]
    fn direct_branch_targets() {
        // blx #6
        assert_eq!(
            target(decode_arm(0x1000, 0xFB00_0001)),
            Some((0x100E, Isa::Thumb, true))
        );
        // beq #-8, b #-8, cbz r0, #4
        for (opcode, address) in [(0xD0FC, 0xFFC), (0xE7FC, 0xFFC), (0xB110, 0x1008)] {
            assert_eq!(
                target(decode_thumb16(0x1000, opcode)),
                Some((address, Isa::Thumb, false)),
                "{opcode:#x}"
            );
        }
        // bl #-4
        assert_eq!(
            target(decode_thumb32(0x1000, 0xF7FF_FFFE)),
            Some((0x1000, Isa::Thumb, true))
        );
        // blx #8, from an address that is not word aligned
        assert_eq!(
            target(decode_thumb32(0x1002, 0xF000_E804)),
            Some((0x100C, Isa::Arm, true))
        );
        // beq.w #0x100
        assert_eq!(
            target(decode_thumb32(0x1000, 0xF000_8080)),
            Some((0x1104, Isa::Thumb, false))
        );
    }

    #[test]
    fn indirect_branches_and_returns() {
        let is_return = |flow| match flow {
            Flow::Indirect { is_return, .. } => Some(is_return),
            _ => None,
        };
        // bx lr; pop {pc}; ldm sp!, {r4, pc}; movs pc, lr; subs pc, lr, #4; ldm sp!, {r0, pc}^
        for opcode in [
            BX_LR,
            0xE49D_F004,
            0xE8BD_8010,
            0xE1B0_F00E,
            0xE25E_F004,
            0xE8FD_8001,
        ] {
            assert_eq!(is_return(decode_arm(0, opcode)), Some(true), "{opcode:#x}");
        }
        // bx r0; ldr pc, [pc, #4]; mov pc, r0
        for opcode in [0xE12F_FF10, 0xE59F_F004, 0xE1A0_F000] {
            assert_eq!(is_return(decode_arm(0, opcode)), Some(false), "{opcode:#x}");
        }
        // nop; cmp r0, #0; msr cpsr_c, #0xd3; cmp r0, r1; ldr r0, [r1]; mrs r0, cpsr; mul r0, r1, r2
        for opcode in [
            NOP,
            0xE350_0000,
            0xE321_F0D3,
            0xE150_0001,
            0xE591_0000,
            0xE10F_0000,
            0xE000_0291,
        ] {
            assert_eq!(decode_arm(0, opcode), Flow::Next, "{opcode:#x}");
        }
        // isb; mcr p15, 0, r0, c7, c5, 4
        for opcode in [0xF57F_F06F, 0xEE07_0F95] {
            assert_eq!(decode_arm(0, opcode), Flow::Barrier, "{opcode:#x}");
        }
        assert_eq!(is_return(decode_thumb16(0, 0x4770)), Some(true));
        assert_eq!(is_return(decode_thumb16(0, 0xBD10)), Some(true));
        assert_eq!(is_return(decode_thumb32(0, 0xE8BD_8010)), Some(true));
        assert_eq!(decode_thumb32(0, 0xF3BF_8F6F), Flow::Barrier);
        // svc #0
        assert_eq!(decode_thumb16(0, 0xDF00), Flow::Next);
    }
}

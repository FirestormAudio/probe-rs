//! Decoder for the Program Flow Trace (PFT) packets of a Program Trace Macrocell (PTM).
//!
//! The packet formats are specified in ARM IHI 0035. Cycle-accurate traces and context IDs are not
//! supported, [`ProgramTraceMacrocell::enable`](super::ProgramTraceMacrocell::enable) turns both
//! off.
//!
//! ```
//! use probe_rs::architecture::arm::component::ptm_decoder::{Decoder, PtmPacket};
//!
//! let data = [0, 0, 0, 0, 0, 0x80, 0x0C];
//! let packets: Vec<_> = Decoder::new(&data).collect();
//! assert_eq!(packets, [PtmPacket::Sync, PtmPacket::Trigger]);
//! ```

use std::fmt;

/// The instruction set at an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub enum Isa {
    /// ARM
    #[default]
    Arm,
    /// Thumb or ThumbEE
    Thumb,
    /// Jazelle
    Jazelle,
}

/// Why the PTM output an I-Sync packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum ISyncReason {
    /// Periodic synchronization. The trace is continuous.
    Periodic,
    /// Tracing was enabled.
    TraceEnabled,
    /// Tracing restarted after a FIFO overflow, which lost a part of the trace.
    Overflow,
    /// The core left Debug state.
    DebugExit,
}

/// A decoded PFT packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "type")]
pub enum PtmPacket {
    /// A-Sync: the alignment of the packets is known from here on.
    Sync,

    /// I-Sync: the address and state that execution continues with.
    ISync {
        /// Address of the next instruction.
        address: u32,
        /// Instruction set at `address`.
        isa: Isa,
        /// Why the packet was output.
        reason: ISyncReason,
        /// The core is in Non-secure state.
        non_secure: bool,
    },

    /// Execution continues at a new address.
    ///
    /// Without an exception, the core ran up to the next waypoint and took that branch.
    Branch {
        /// The target address.
        address: u32,
        /// Instruction set at `address`.
        isa: Isa,
        /// The number of the exception that caused this, see [`exception_name`].
        exception: Option<u16>,
    },

    /// One or more waypoints were reached. Waypoints are the instructions that can change the
    /// program flow.
    Atom {
        /// Bit n is set if the nth waypoint, from the oldest, passed its condition code check.
        executed: u8,
        /// The number of waypoints, 1 to 5.
        count: u8,
    },

    /// The trigger event occurred.
    Trigger,

    /// The core executed all instructions up to and including this address, which is not a waypoint.
    WaypointUpdate {
        /// Address of the last executed instruction.
        address: u32,
        /// Instruction set at `address`.
        isa: Isa,
    },

    /// The core returned from an exception.
    ExceptionReturn,

    /// The value of the timestamp counter.
    Timestamp {
        /// The timestamp, 48 bits.
        value: u64,
    },

    /// A malformed or reserved packet. Everything up to the next [`PtmPacket::Sync`] is lost.
    Unknown {
        /// The first byte of the packet.
        header: u8,
    },
}

/// The name of an exception number in [`PtmPacket::Branch`].
pub fn exception_name(number: u16) -> &'static str {
    match number {
        1 => "debug halt",
        2 => "secure monitor call",
        3 => "hypervisor entry",
        4 => "asynchronous data abort",
        5 => "ThumbEE check failed",
        8 => "reset",
        9 => "undefined instruction",
        10 => "supervisor call",
        11 => "prefetch abort",
        12 => "synchronous data abort",
        13 => "generic",
        14 => "IRQ",
        15 => "FIQ",
        _ => "reserved",
    }
}

impl fmt::Display for PtmPacket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sync => write!(f, "SYNC"),
            Self::ISync {
                address,
                isa,
                reason,
                non_secure,
            } => {
                write!(f, "ISYNC {address:#010x} {isa:?} {reason:?}")?;
                if *non_secure {
                    write!(f, " NS")?;
                }
                Ok(())
            }
            Self::Branch {
                address,
                isa,
                exception,
            } => {
                write!(f, "BRANCH {address:#010x} {isa:?}")?;
                if let Some(number) = exception {
                    write!(f, " EXCEPTION {number} ({})", exception_name(*number))?;
                }
                Ok(())
            }
            Self::Atom { .. } => write!(f, "ATOM {}", self.atoms().collect::<String>()),
            Self::Trigger => write!(f, "TRIGGER"),
            Self::WaypointUpdate { address, isa } => {
                write!(f, "WAYPOINT {address:#010x} {isa:?}")
            }
            Self::ExceptionReturn => write!(f, "EXCEPTION_RETURN"),
            Self::Timestamp { value } => write!(f, "TIMESTAMP {value}"),
            Self::Unknown { header } => write!(f, "UNKNOWN {header:#04x}"),
        }
    }
}

impl PtmPacket {
    /// The outcomes of a [`PtmPacket::Atom`], from the oldest: 'E' if the waypoint passed its
    /// condition code check, 'N' if not.
    pub fn atoms(&self) -> impl Iterator<Item = char> + use<> {
        let (executed, count) = match *self {
            Self::Atom { executed, count } => (executed, count),
            _ => (0, 0),
        };
        (0..count).map(move |n| if executed >> n & 1 != 0 { 'E' } else { 'N' })
    }
}

/// Iterator over the packets in a trace.
///
/// Skips everything before the first A-Sync, and after a malformed packet until the next one.
pub struct Decoder<'a> {
    data: &'a [u8],
    synced: bool,
    /// The last address, which the next packet may update in part. Unknown after an A-Sync that
    /// follows a gap.
    address: Option<u32>,
    isa: Isa,
    timestamp: u64,
}

impl<'a> Decoder<'a> {
    /// Decode the trace of a single PTM, without the framing of the trace formatter.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            synced: false,
            address: None,
            isa: Isa::default(),
            timestamp: 0,
        }
    }

    fn take(&mut self) -> Option<u8> {
        let (&byte, rest) = self.data.split_first()?;
        self.data = rest;
        Some(byte)
    }

    /// Skip past the next A-Sync, at least five 0x00 and then 0x80.
    fn find_async(&mut self) -> Option<()> {
        let start = self
            .data
            .windows(6)
            .position(|window| window == [0, 0, 0, 0, 0, 0x80])?;
        self.data = &self.data[start + 6..];
        Some(())
    }

    /// Parse the address in a branch address or waypoint update packet, of which `first` is the
    /// first byte. The address is compressed: only the low bits that changed are transmitted.
    ///
    /// Returns whether an exception information byte follows.
    fn parse_address(&mut self, first: u8) -> Option<bool> {
        let mut value = u32::from(first & 0x7E);
        let mut bits = 7;
        let mut last = first;
        let mut length = 1;

        while last & 0x80 != 0 && length < 4 {
            last = self.take()?;
            length += 1;
            // Bit 6 of the last byte is not a part of the address.
            let payload = if last & 0x80 != 0 { 0x7F } else { 0x3F };
            value |= u32::from(last & payload) << bits;
            bits += if last & 0x80 != 0 { 7 } else { 6 };
        }

        // The fifth byte also has the instruction set, which is unchanged otherwise.
        if last & 0x80 != 0 {
            last = self.take()?;
            length += 1;
            let payload;
            (self.isa, payload) = if last & 0x20 != 0 {
                (Isa::Jazelle, 0x1F)
            } else if last & 0x10 != 0 {
                (Isa::Thumb, 0x0F)
            } else {
                (Isa::Arm, 0x07)
            };
            // Jazelle addresses take the 32nd bit from here, after the shift below.
            let high = u64::from(last & payload) << bits;
            let full = u64::from(value) | high;
            self.address = Some(match self.isa {
                Isa::Arm => full << 1,
                Isa::Thumb => full,
                Isa::Jazelle => full >> 1,
            } as u32);
        } else if let Some(previous) = self.address {
            // The transmitted bits count instructions, whose size depends on the instruction set.
            let (value, bits) = match self.isa {
                Isa::Arm => (value << 1, bits + 1),
                Isa::Thumb => (value, bits),
                Isa::Jazelle => (value >> 1, bits - 1),
            };
            let mask = (1 << bits) - 1;
            self.address = Some(previous & !mask | value & mask);
        }

        Some(length > 1 && last & 0x40 != 0)
    }

    fn parse_branch(&mut self, header: u8) -> Option<Option<PtmPacket>> {
        let mut exception = None;
        if self.parse_address(header)? {
            let info = self.take()?;
            let mut number = u16::from(info >> 1 & 0xF);
            if info & 0x80 != 0 {
                number |= u16::from(self.take()? & 0x1F) << 4;
            }
            // A branch that only changes the security state has the number 0.
            exception = (number != 0).then_some(number);
        }
        Some(self.address.map(|address| PtmPacket::Branch {
            address,
            isa: self.isa,
            exception,
        }))
    }

    fn parse_waypoint_update(&mut self) -> Option<Option<PtmPacket>> {
        let first = self.take()?;
        let before = self.data.len();
        let has_info = self.parse_address(first)?;
        // Only the five byte form has an information byte.
        if has_info && before - self.data.len() == 4 {
            self.take()?;
        }
        Some(self.address.map(|address| PtmPacket::WaypointUpdate {
            address,
            isa: self.isa,
        }))
    }

    fn parse_isync(&mut self) -> Option<PtmPacket> {
        let mut bytes = [0; 4];
        for byte in &mut bytes {
            *byte = self.take()?;
        }
        let info = self.take()?;

        let address = u32::from_le_bytes(bytes);
        self.address = Some(address & !1);
        self.isa = if address & 1 != 0 {
            Isa::Thumb
        } else {
            Isa::Arm
        };

        Some(PtmPacket::ISync {
            address: address & !1,
            isa: self.isa,
            reason: match info >> 5 & 0b11 {
                0 => ISyncReason::Periodic,
                1 => ISyncReason::TraceEnabled,
                2 => ISyncReason::Overflow,
                _ => ISyncReason::DebugExit,
            },
            non_secure: info & 1 << 3 != 0,
        })
    }

    /// Only the low bits of the timestamp that changed are transmitted.
    fn parse_timestamp(&mut self) -> Option<PtmPacket> {
        let mut value = 0;
        let mut bits = 0;
        for index in 0..7 {
            let byte = self.take()?;
            let (payload, width) = if index < 6 { (0x7F, 7) } else { (0x3F, 6) };
            value |= u64::from(byte & payload) << bits;
            bits += width;
            if byte & 0x80 == 0 {
                break;
            }
        }
        self.timestamp = self.timestamp >> bits << bits | value;
        Some(PtmPacket::Timestamp {
            value: self.timestamp,
        })
    }

    /// Parse an atom header. The bits below the highest set bit, other than bit 0, are the atoms.
    /// The oldest atom is in the highest bit. A clear bit is an E atom.
    fn parse_atoms(header: u8) -> Option<PtmPacket> {
        let marker = (2..=6).rev().find(|bit| header >> bit & 1 != 0)?;
        let count = marker - 1;
        let executed = (0..count)
            .filter(|n| header >> (count - n) & 1 == 0)
            .fold(0, |executed, n| executed | 1 << n);
        Some(PtmPacket::Atom { executed, count })
    }
}

impl Iterator for Decoder<'_> {
    type Item = PtmPacket;

    fn next(&mut self) -> Option<PtmPacket> {
        if !self.synced {
            self.find_async()?;
            self.synced = true;
            return Some(PtmPacket::Sync);
        }

        // An incomplete packet at the end of the data ends the iteration.
        loop {
            let header = self.take()?;
            let packet = match header {
                0x00 => {
                    let zeros = self.data.iter().take_while(|&&byte| byte == 0).count();
                    if zeros == self.data.len() {
                        return None;
                    }
                    let is_async = zeros >= 4 && self.data[zeros] == 0x80;
                    if is_async {
                        self.data = &self.data[zeros + 1..];
                    }
                    is_async.then_some(PtmPacket::Sync)
                }
                0x08 => Some(self.parse_isync()?),
                0x0C => Some(PtmPacket::Trigger),
                // VMID
                0x3C => {
                    self.take()?;
                    continue;
                }
                0x42 | 0x46 => Some(self.parse_timestamp()?),
                // Ignore
                0x66 => continue,
                // Without a known address, skip the packets that would update it.
                0x72 => match self.parse_waypoint_update()? {
                    Some(packet) => Some(packet),
                    None => continue,
                },
                0x76 => Some(PtmPacket::ExceptionReturn),
                _ if header & 1 != 0 => match self.parse_branch(header)? {
                    Some(packet) => Some(packet),
                    None => continue,
                },
                _ if header & 0x80 != 0 => Self::parse_atoms(header),
                _ => None,
            };

            return Some(packet.unwrap_or_else(|| {
                self.synced = false;
                self.address = None;
                PtmPacket::Unknown { header }
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASYNC: [u8; 6] = [0, 0, 0, 0, 0, 0x80];

    /// Decode an A-Sync and then `data`, and return the packets after the A-Sync.
    fn decode(data: &[u8]) -> Vec<PtmPacket> {
        let data = [&ASYNC, data].concat();
        let mut decoder = Decoder::new(&data);
        assert_eq!(decoder.next(), Some(PtmPacket::Sync));
        decoder.collect()
    }

    fn branch(address: u32, isa: Isa) -> PtmPacket {
        PtmPacket::Branch {
            address,
            isa,
            exception: None,
        }
    }

    const E: PtmPacket = PtmPacket::Atom {
        executed: 1,
        count: 1,
    };

    #[test]
    fn data_before_the_first_async_is_skipped() {
        let data = [&[0xAB, 0x0C, 0x00][..], &ASYNC, &[0x0C]].concat();
        let packets: Vec<_> = Decoder::new(&data).collect();
        assert_eq!(packets, [PtmPacket::Sync, PtmPacket::Trigger]);
    }

    #[test]
    fn isync_info() {
        assert_eq!(
            decode(&[0x08, 0x45, 0x23, 0x01, 0x20, 0x48]),
            [PtmPacket::ISync {
                address: 0x2001_2344,
                isa: Isa::Thumb,
                reason: ISyncReason::Overflow,
                non_secure: true,
            }]
        );
    }

    #[test]
    fn short_branch_updates_low_bits() {
        // The last byte has six address bits.
        let packets = decode(&[0x08, 0x45, 0x23, 0x01, 0x20, 0x21, 0xC1, 0x30, 0x84, 0x0C]);
        assert_eq!(
            packets[1..],
            [branch(0x2001_3840, Isa::Thumb), E, PtmPacket::Trigger]
        );

        // In ARM state, the bits are those of a word address.
        let packets = decode(&[0x08, 0x00, 0x00, 0x00, 0x20, 0x21, 0xC1, 0x30]);
        assert_eq!(packets[1..], [branch(0x2000_3080, Isa::Arm)]);
    }

    #[test]
    fn full_branch_sets_address_and_isa() {
        // 0x2000_3080 >> 1 and >> 0, in groups of 7 bits after the first 7.
        assert_eq!(
            decode(&[0xC1, 0xB0, 0x80, 0x80, 0x01]),
            [branch(0x2000_3080, Isa::Arm)]
        );
        assert_eq!(
            decode(&[0xC1, 0xB0, 0x80, 0x80, 0x12]),
            [branch(0x2000_1840, Isa::Thumb)]
        );
    }

    #[test]
    fn short_branch_without_a_known_address_is_skipped() {
        assert_eq!(decode(&[0xC1, 0x30, 0x0C]), [PtmPacket::Trigger]);
    }

    #[test]
    fn exception_branch() {
        // One and two exception information bytes, IRQ in Secure state.
        for info in [&[0x1C][..], &[0x9C, 0x00]] {
            let data = [&[0xC1, 0xB0, 0x80, 0x80, 0x41][..], info, &[0x0C]].concat();
            assert_eq!(
                decode(&data),
                [
                    PtmPacket::Branch {
                        address: 0x2000_3080,
                        isa: Isa::Arm,
                        exception: Some(14),
                    },
                    PtmPacket::Trigger
                ]
            );
        }
    }

    #[test]
    fn waypoint_update_changes_the_address() {
        let packets = decode(&[
            0x08, 0x01, 0x00, 0x00, 0x20, 0x21, 0x72, 0x80, 0x82, 0x90, 0x01, 0x11,
        ]);
        assert_eq!(
            packets[1..],
            [
                PtmPacket::WaypointUpdate {
                    address: 0x2024_0100,
                    isa: Isa::Thumb,
                },
                branch(0x2024_0110, Isa::Thumb),
            ]
        );
    }

    #[test]
    fn full_waypoint_update_with_info_byte() {
        assert_eq!(
            decode(&[0x72, 0xC0, 0xB0, 0x80, 0x80, 0x41, 0x40, 0x0C]),
            [
                PtmPacket::WaypointUpdate {
                    address: 0x2000_3080,
                    isa: Isa::Arm,
                },
                PtmPacket::Trigger
            ]
        );
    }

    #[test]
    fn timestamp_updates_low_bits() {
        assert_eq!(
            decode(&[0x42, 0xC5, 0xC6, 0x04, 0x42, 0x46]),
            [
                PtmPacket::Timestamp { value: 0x12345 },
                PtmPacket::Timestamp { value: 0x12346 }
            ]
        );
    }

    #[test]
    fn timestamp_has_at_most_seven_bytes() {
        let data = [0x46, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x3F, 0x0C];
        assert_eq!(
            decode(&data),
            [
                PtmPacket::Timestamp {
                    value: (1 << 48) - 1
                },
                PtmPacket::Trigger
            ]
        );
    }

    #[test]
    fn atoms_are_ordered_from_the_oldest() {
        let atoms = |header| {
            let [packet] = decode(&[header])[..] else {
                panic!("expected one packet");
            };
            packet.atoms().collect::<String>()
        };
        assert_eq!(atoms(0x84), "E");
        assert_eq!(atoms(0x86), "N");
        assert_eq!(atoms(0x8A), "EN");
        assert_eq!(atoms(0x9A), "NEN");
        assert_eq!(atoms(0xA2), "EEEN");
        assert_eq!(atoms(0xE0), "NEEEE");
    }

    #[test]
    fn packets_without_information_are_skipped() {
        // VMID, whose payload is not a packet, and ignore.
        assert_eq!(decode(&[0x3C, 0x0C, 0x66, 0x84]), [E]);
    }

    #[test]
    fn reserved_header_loses_synchronization() {
        let data = [&[0x70, 0x0C][..], &ASYNC, &[0x0C]].concat();
        assert_eq!(
            decode(&data),
            [
                PtmPacket::Unknown { header: 0x70 },
                PtmPacket::Sync,
                PtmPacket::Trigger
            ]
        );
    }
}

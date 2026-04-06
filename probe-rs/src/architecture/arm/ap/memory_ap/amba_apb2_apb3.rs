#![allow(non_snake_case)]
use super::DataSizeSetup;
use crate::architecture::arm::{
    ArmError, DapAccess, FullyQualifiedApAddress,
    ap::{
        AccessPortType, AddressIncrement, ApAccess, ApRegAccess, ApRegister, BASE, BASE2,
        BaseAddrFormat, CFG, DataSize, define_ap_register,
    },
};

/// Memory AP
///
/// The memory AP can be used to access a memory-mapped
/// set of debug resources of the attached system.
#[derive(Debug, Clone)]
pub struct AmbaApb2Apb3 {
    address: FullyQualifiedApAddress,
    csw: CSW,
    cfg: CFG,
}

impl AmbaApb2Apb3 {
    /// Creates a new AmbaAhb3 with `address` as base address.
    pub fn new<P: DapAccess>(
        probe: &mut P,
        address: FullyQualifiedApAddress,
    ) -> Result<Self, ArmError> {
        // Read CSW last, so the CSW write below needs no change of register bank.
        let cfg = probe.read_raw_ap_register(&address, CFG::ADDRESS)?;
        let csw = probe.read_raw_ap_register(&address, CSW::ADDRESS)?;

        let (csw, cfg) = (csw.try_into()?, cfg.try_into()?);

        let me = Self { address, csw, cfg };
        let mut csw = me.csw;
        csw.set_DbgSwEnable(true);
        csw.set_AddrInc(AddressIncrement::Single);
        probe.write_ap_register(&me, csw)?;
        Ok(Self { csw, ..me })
    }
}

impl super::MemoryApType for AmbaApb2Apb3 {
    type CSW = CSW;

    fn base_address<P: ApAccess + ?Sized>(&self, probe: &mut P) -> Result<u64, ArmError> {
        let base_register: BASE = probe.read_ap_register(self)?;
        let raw_base = u32::from(base_register);

        if !base_register.present() {
            let base_address = u64::from(raw_base & 0xFFFF_F000);

            if base_address != 0 {
                tracing::warn!(
                    raw_base = format_args!("{raw_base:#010x}"),
                    base_address = format_args!("{base_address:#010x}"),
                    "Using raw APB-AP BASE value without ADIv5 present bit"
                );
                return Ok(base_address);
            }

            return Err(ArmError::Other("debug entry not present".to_string()));
        }

        let mut base_address = if BaseAddrFormat::ADIv5 == base_register.Format() {
            let base2: BASE2 = probe.read_ap_register(self)?;
            u64::from(base2.BASEADDR()) << 32
        } else {
            0
        };
        base_address |= u64::from(base_register.BASEADDR() << 12);

        Ok(base_address)
    }

    fn status<P: ApAccess + ?Sized>(&mut self, probe: &mut P) -> Result<CSW, ArmError> {
        const { assert!(crate::architecture::arm::ap::CSW::ADDRESS == CSW::ADDRESS) };
        self.csw = probe.read_ap_register(self)?;
        Ok(self.csw)
    }

    fn datasize_setup(&self, data_size: DataSize) -> Result<DataSizeSetup, ArmError> {
        match data_size {
            DataSize::U32 => Ok(DataSizeSetup::Ready),
            _ => Err(ArmError::UnsupportedTransferWidth(
                data_size.to_byte_count() * 8,
            )),
        }
    }

    fn note_datasize(&mut self, _data_size: DataSize) {}

    fn try_set_datasize<P: ApAccess + ?Sized>(
        &mut self,
        _probe: &mut P,
        data_size: DataSize,
    ) -> Result<(), ArmError> {
        match data_size {
            DataSize::U32 => Ok(()),
            _ => Err(ArmError::UnsupportedTransferWidth(
                data_size.to_byte_count() * 8,
            )),
        }
    }

    fn has_large_address_extension(&self) -> bool {
        self.cfg.LA()
    }

    fn has_large_data_extension(&self) -> bool {
        self.cfg.LD()
    }

    fn supports_only_32bit_data_size(&self) -> bool {
        // APB2 and APB3 AP only support 32bit accesses
        true
    }
}

impl AccessPortType for AmbaApb2Apb3 {
    fn ap_address(&self) -> &FullyQualifiedApAddress {
        &self.address
    }
}

impl ApRegAccess<CSW> for AmbaApb2Apb3 {}

super::attached_regs_to_mem_ap!(memory_ap_regs => AmbaApb2Apb3);

define_ap_register!(
    /// Control and Status Word register
    ///
    /// The control and status word register (CSW) is used
    /// to configure memory access through the memory AP.
    name: CSW,
    address: 0x00,
    fields: [
        /// Is debug software access enabled.
        pub DbgSwEnable, set_DbgSwEnable: 31;
        /// A transfer is in progress.
        /// Can be used to poll whether an aborted transaction has completed.
        /// Read only.
        pub TrInProg, set_TrInProg: 7;
        /// `1` if transactions can be issued through this access port at the moment.
        /// Read only.
        pub DeviceEn, set_DeviceEn: 6;
        /// Address Auto Increment.
        /// This AP does not support the Packed mode of transfer.
        pub u8, from into AddressIncrement, AddrInc, set_AddrInc: 5, 4;
        /// The access size of this memory AP.
        /// Only supports word accesses.
        pub u8, from into DataSize, Size, set_Size: 2, 0;
    ]
);

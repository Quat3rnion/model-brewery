//! The disk that a GGUF conversion needs. The engine checks it before it
//! writes, and the controller checks it before a rotation search submits.

/// The operator's reserve for the converter, in bytes.
pub const CONVERTER_RESERVE: &str = "BREWERY_CONVERTER_DISK_RESERVE_BYTES";

/// An HF or standalone export: the transient BF16 file and the output.
pub fn export_bytes(input: u64) -> Option<u64> {
    input.checked_mul(4)
}

/// What must be free for `payload` bytes of output: 5 % more, 64 MiB and the
/// reserve.
pub fn required(payload: u64, reserve: u64) -> u128 {
    let payload = u128::from(payload);
    payload + payload / 20 + (64 << 20) + u128::from(reserve)
}

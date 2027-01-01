use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use std::{ffi::c_void, marker::PhantomData, ops::Deref, ptr::NonNull};

pub type Buffer = ProtocolObject<dyn MTLBuffer>;

/// Read-only array of `T` in a Metal buffer
pub struct MtlVec<T> {
    /// `None` only if the array is empty
    buffer: Option<Retained<Buffer>>,
    byte_offset: usize,
    /// number of elements
    pub n: usize,
    phantom: PhantomData<T>,
}

/// Array of `T` in a Metal buffer that is written by a kernel
pub struct MtlVecMut<T>(MtlVec<T>);

impl<T> Deref for MtlVecMut<T> {
    type Target = MtlVec<T>;
    fn deref(&self) -> &MtlVec<T> {
        &self.0
    }
}

impl<T> MtlVec<T> {
    /// View of `n` elements from `byte_offset` in an existing buffer. The buffer is retained and not copied.
    ///
    /// # Safety
    /// `buffer` must be null or point to a valid object that conforms to `MTLBuffer`
    pub unsafe fn from_raw(
        buffer: *mut c_void,
        byte_offset: usize,
        n: usize,
    ) -> Result<Self, String> {
        let buffer = unsafe { Retained::retain(buffer as *mut Buffer) };
        let num_byte = n
            .checked_mul(size_of::<T>())
            .and_then(|num_byte| num_byte.checked_add(byte_offset))
            .ok_or("the size of the array overflows")?;
        match &buffer {
            None if n != 0 => return Err("the buffer is null but the array is not empty".into()),
            Some(buffer) if num_byte > buffer.length() => {
                return Err(format!(
                    "the array ends at {num_byte} bytes, but the buffer has {} bytes",
                    buffer.length()
                ));
            }
            _ => {}
        }
        if !byte_offset.is_multiple_of(align_of::<T>()) {
            return Err(format!("the offset {byte_offset} bytes is not aligned"));
        }
        Ok(Self {
            buffer,
            byte_offset,
            n,
            phantom: PhantomData,
        })
    }

    pub(crate) fn buffer(&self) -> Option<&Buffer> {
        self.buffer.as_deref()
    }

    pub(crate) fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// Copy the array to the host. The buffer must be accessible from the CPU.
    pub fn copy_to_host(&self) -> Result<Vec<T>, String>
    where
        T: Copy,
    {
        use objc2_metal::{MTLResource, MTLStorageMode};
        let Some(buffer) = &self.buffer else {
            return Ok(vec![]);
        };
        if buffer.storageMode() != MTLStorageMode::Shared {
            return Err("the buffer is not accessible from the CPU".into());
        }
        // the range and the alignment are checked in the constructor
        let slice = unsafe {
            let ptr = buffer.contents().as_ptr().byte_add(self.byte_offset);
            std::slice::from_raw_parts(ptr as *const T, self.n)
        };
        Ok(slice.to_vec())
    }
}

impl<T> MtlVecMut<T> {
    /// Same as [`MtlVec::from_raw`] for the array that is written
    ///
    /// # Safety
    /// See [`MtlVec::from_raw`]. The array must not be accessed from elsewhere while a kernel writes it.
    pub unsafe fn from_raw(
        buffer: *mut c_void,
        byte_offset: usize,
        n: usize,
    ) -> Result<Self, String> {
        Ok(Self(unsafe { MtlVec::from_raw(buffer, byte_offset, n)? }))
    }

    /// New array in the memory shared with the CPU, which has a copy of `slice`
    pub fn from_slice(device: &ProtocolObject<dyn MTLDevice>, slice: &[T]) -> Result<Self, String>
    where
        T: Copy,
    {
        let buffer = if slice.is_empty() {
            None
        } else {
            // the buffer copies the bytes during the call
            let buffer = unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::from(slice).cast(),
                    size_of_val(slice),
                    MTLResourceOptions::StorageModeShared,
                )
            };
            Some(buffer.ok_or("failed to allocate a Metal buffer")?)
        };
        Ok(Self(MtlVec {
            buffer,
            byte_offset: 0,
            n: slice.len(),
            phantom: PhantomData,
        }))
    }
}

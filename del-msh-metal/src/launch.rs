use crate::MtlVec;
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLSize,
};
use std::{
    collections::HashMap,
    ptr::NonNull,
    sync::{Mutex, PoisonError},
};

pub type Queue = ProtocolObject<dyn MTLCommandQueue>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

// necessary for `MTLCreateSystemDefaultDevice`
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

/// macOS aborts a command buffer that occupies the GPU for several seconds.
/// Submit the kernels after this number of launches such that many iterations on a large mesh are not aborted.
const MAX_LAUNCH_PER_COMMAND_BUFFER: usize = 64;

/// New command queue on the default device
pub fn create_command_queue() -> Result<Retained<Queue>, String> {
    MTLCreateSystemDefaultDevice()
        .ok_or("no Metal device")?
        .newCommandQueue()
        .ok_or_else(|| "failed to create a Metal command queue".into())
}

/// Run the kernels launched in `f` in order, and wait for all of them
pub(crate) fn run(
    queue: &Queue,
    f: impl FnOnce(&mut Launcher) -> Result<(), String>,
) -> Result<(), String> {
    autoreleasepool(|_| {
        let mut launcher = Launcher {
            queue,
            active: None,
            num_launch: 0,
        };
        f(&mut launcher)?;
        launcher.submit()
    })
}

struct Active {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

pub(crate) struct Launcher<'a> {
    queue: &'a Queue,
    active: Option<Active>,
    num_launch: usize,
}

impl Launcher<'_> {
    /// Launch a kernel with `num_thread` threads
    /// * `module` - name of the file in the `metal` directory
    /// * `set_args` - set the arguments of the kernel in the order of their buffer indices
    pub(crate) fn launch(
        &mut self,
        module: &'static str,
        kernel: &'static str,
        num_thread: usize,
        set_args: impl FnOnce(&mut Builder),
    ) -> Result<(), String> {
        to_u32(num_thread)?;
        if num_thread == 0 {
            return Ok(());
        }
        let pipeline = get_pipeline(&self.queue.device(), module, kernel)?;
        if self.num_launch == MAX_LAUNCH_PER_COMMAND_BUFFER {
            self.submit()?;
        }
        let encoder = &self.active()?.encoder;
        encoder.setComputePipelineState(&pipeline);
        set_args(&mut Builder { encoder, i_arg: 0 });
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(num_thread),
            size(pipeline.maxTotalThreadsPerThreadgroup().min(num_thread)),
        );
        // the next kernel reads the output of this one, also if the buffers do not track the hazards
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.num_launch += 1;
        Ok(())
    }

    fn active(&mut self) -> Result<&Active, String> {
        if self.active.is_none() {
            let command_buffer = self
                .queue
                .commandBuffer()
                .ok_or("failed to create a Metal command buffer")?;
            let encoder = command_buffer
                .computeCommandEncoder()
                .ok_or("failed to create a Metal command encoder")?;
            self.active = Some(Active {
                command_buffer,
                encoder,
            });
        }
        self.active
            .as_ref()
            .ok_or_else(|| "no command encoder".into())
    }

    /// Submit the launched kernels and wait for them
    fn submit(&mut self) -> Result<(), String> {
        self.num_launch = 0;
        let Some(active) = self.active.take() else {
            return Ok(());
        };
        active.encoder.endEncoding();
        active.command_buffer.commit();
        active.command_buffer.waitUntilCompleted();
        if active.command_buffer.status() == MTLCommandBufferStatus::Completed {
            return Ok(());
        }
        Err(match active.command_buffer.error() {
            Some(e) => format!("Metal command buffer failed: {}", e.localizedDescription()),
            None => "Metal command buffer failed".into(),
        })
    }
}

impl Drop for Launcher<'_> {
    fn drop(&mut self) {
        // Metal aborts the process if an encoder is released before the end of the encoding
        if let Some(active) = self.active.take() {
            active.encoder.endEncoding();
        }
    }
}

/// Set the arguments of a kernel from the buffer index 0
pub(crate) struct Builder<'a> {
    encoder: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
    i_arg: usize,
}

impl Builder<'_> {
    pub(crate) fn arg_vec<T>(&mut self, v: &MtlVec<T>) {
        // the range of the array is checked when `v` is made
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(v.buffer(), v.byte_offset(), self.i_arg);
        }
        self.i_arg += 1;
    }

    pub(crate) fn arg_u32(&mut self, v: u32) {
        self.arg_bytes(&v.to_ne_bytes());
    }

    pub(crate) fn arg_f32(&mut self, v: f32) {
        self.arg_bytes(&v.to_ne_bytes());
    }

    fn arg_bytes(&mut self, v: &[u8; 4]) {
        // the value is copied in this function
        unsafe {
            self.encoder.setBytes_length_atIndex(
                NonNull::from(v).cast(),
                size_of_val(v),
                self.i_arg,
            );
        }
        self.i_arg += 1;
    }
}

/// Compile the kernel at the first call
fn get_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    module: &'static str,
    kernel: &'static str,
) -> Result<Pipeline, String> {
    type Key = (u64, &'static str, &'static str);
    static CACHE: Mutex<Option<HashMap<Key, Pipeline>>> = Mutex::new(None);
    let key = (device.registryID(), module, kernel);
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    let cache = cache.get_or_insert_default();
    if let Some(pipeline) = cache.get(&key) {
        return Ok(pipeline.clone());
    }
    let source =
        crate::kernels::get(module).ok_or_else(|| format!("missing kernel file: {module}"))?;
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), None)
        .map_err(|e| format!("{module}.metal: {}", e.localizedDescription()))?;
    let function = library
        .newFunctionWithName(&NSString::from_str(kernel))
        .ok_or_else(|| format!("missing kernel: {kernel} in {module}.metal"))?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| format!("{kernel}: {}", e.localizedDescription()))?;
    cache.insert(key, pipeline.clone());
    Ok(pipeline)
}

pub(crate) fn to_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("the size {n} exceeds uint32"))
}

#[test]
fn test_error_is_returned() {
    let queue = create_command_queue().unwrap();
    // the encoder is open when the second launch fails
    let result = run(&queue, |l| {
        let v = crate::MtlVecMut::from_slice(&queue.device(), &[1f32])?;
        l.launch("array1d", "copy_u32", 1, |b| {
            b.arg_vec(&v);
            b.arg_vec(&v);
        })?;
        l.launch("array1d", "no_such_kernel", 1, |_| {})
    });
    assert!(result.unwrap_err().contains("no_such_kernel"));
}

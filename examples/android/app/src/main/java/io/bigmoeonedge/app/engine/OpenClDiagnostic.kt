package io.bigmoeonedge.app.engine

import android.content.Context
import android.os.Build
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import java.io.File
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/** Optional native test, only staged in a diagnostic APK. Never runs automatically. */
object OpenClDiagnostic {
    private const val executable = "libbmoe-opencl-stream-test.so"
    fun available(context: Context) = File(context.applicationInfo.nativeLibraryDir, executable).isFile

    private const val hardwareExecutable = "libbmoe-snapdragon-probe.so"
    fun hardwareAvailable(context: Context) = File(context.applicationInfo.nativeLibraryDir, hardwareExecutable).isFile

    suspend fun run(context: Context): String = runChild(context, executable,
        listOf(File(context.applicationInfo.nativeLibraryDir, "libggml-opencl.so").absolutePath),
        "OpenCL streamed upload diagnostic", 180)

    suspend fun hardware(context: Context, npu: Boolean): String = runChild(context, hardwareExecutable,
        listOf(if (npu) "--npu" else "--cpu", context.applicationInfo.nativeLibraryDir),
        if (npu) "NNAPI/FastRPC capability diagnostic" else "CPU MoE capability diagnostic", 180)

    suspend fun gpuMoe(context: Context): String = runChild(context, hardwareExecutable,
        listOf("--gpu-moe", context.applicationInfo.nativeLibraryDir),
        "Experimental OpenCL expert matmul diagnostic", 180)

    suspend fun gpuMoeBatch(context: Context): String = runChild(context, hardwareExecutable,
        listOf("--gpu-moe-batch", context.applicationInfo.nativeLibraryDir),
        "Experimental OpenCL indexed expert upload diagnostic", 180)

    private suspend fun runChild(context: Context, binary: String, args: List<String>, label: String, seconds: Long): String = runInterruptible(Dispatchers.IO) {
        val dir = context.applicationInfo.nativeLibraryDir
        val child = ProcessBuilder(listOf(File(dir, binary).absolutePath) + args)
            .redirectErrorStream(true)
            .directory(context.cacheDir)
            .apply { environment()["LD_LIBRARY_PATH"] = "$dir:/system/lib64:/vendor/lib64" }
            .start()
        val tail = StringBuilder()
        val reader = thread(name = "bmoe-opencl-report", isDaemon = true) {
            runCatching {
                child.inputStream.bufferedReader().use { stream ->
                    val chunk = CharArray(4096)
                    while (true) {
                        val n = stream.read(chunk)
                        if (n < 0) break
                        synchronized(tail) {
                            tail.append(chunk, 0, n)
                            if (tail.length > 131072) tail.delete(0, tail.length - 131072)
                        }
                    }
                }
            }
        }
        try {
            val completed = child.waitFor(seconds, TimeUnit.SECONDS)
            if (!completed) child.destroyForcibly()
            reader.join(1000)
            val status = if (completed) "exit ${child.exitValue()}" else "timed out after ${seconds}s"
            val soc = if (Build.VERSION.SDK_INT >= 31) " SoC=${Build.SOC_MANUFACTURER}/${Build.SOC_MODEL}" else ""
        "$label ($status)\nDevice=${Build.MODEL} Android=${Build.VERSION.RELEASE}$soc\n" +
            synchronized(tail) { tail.toString() }
        } finally {
            if (child.isAlive) child.destroyForcibly()
        }
    }
}

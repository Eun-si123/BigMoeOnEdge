package io.bigmoeonedge.app.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import java.io.File
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/** Optional native test, only staged in a diagnostic APK. Never runs automatically. */
object OpenClDiagnostic {
    private const val executable = "libbmoe-opencl-stream-test.so"
    fun available(context: Context) = File(context.applicationInfo.nativeLibraryDir, executable).isFile

    suspend fun run(context: Context): String = runInterruptible(Dispatchers.IO) {
        val dir = context.applicationInfo.nativeLibraryDir
        val child = ProcessBuilder(File(dir, executable).absolutePath, File(dir, "libggml-opencl.so").absolutePath)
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
            val completed = child.waitFor(180, TimeUnit.SECONDS)
            if (!completed) child.destroyForcibly()
            reader.join(1000)
            val status = if (completed) "exit ${child.exitValue()}" else "timed out after 180s"
            "OpenCL streamed upload diagnostic ($status)\n" + synchronized(tail) { tail.toString() }
        } finally {
            if (child.isAlive) child.destroyForcibly()
        }
    }
}

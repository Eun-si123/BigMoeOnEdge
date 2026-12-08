package io.bigmoeonedge.app.engine

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import java.time.Instant

/** User-requested read of Android's own-package history, independent of app process lifetime. */
object AndroidExitReport {
    internal fun reasonName(reason: Int): String = when (reason) {
        ApplicationExitInfo.REASON_UNKNOWN -> "UNKNOWN"
        ApplicationExitInfo.REASON_EXIT_SELF -> "EXIT_SELF"
        ApplicationExitInfo.REASON_SIGNALED -> "SIGNALED"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "LOW_MEMORY"
        ApplicationExitInfo.REASON_CRASH -> "CRASH"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH_NATIVE"
        ApplicationExitInfo.REASON_ANR -> "ANR"
        ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "INITIALIZATION_FAILURE"
        ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "PERMISSION_CHANGE"
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "EXCESSIVE_RESOURCE_USAGE"
        ApplicationExitInfo.REASON_USER_REQUESTED -> "USER_REQUESTED"
        ApplicationExitInfo.REASON_USER_STOPPED -> "USER_STOPPED"
        ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "DEPENDENCY_DIED"
        ApplicationExitInfo.REASON_OTHER -> "OTHER"
        ApplicationExitInfo.REASON_FREEZER -> "FREEZER"
        ApplicationExitInfo.REASON_PACKAGE_STATE_CHANGE -> "PACKAGE_STATE_CHANGE"
        ApplicationExitInfo.REASON_PACKAGE_UPDATED -> "PACKAGE_UPDATED"
        else -> "UNRECOGNIZED"
    }

    fun collect(context: Context): String = buildString {
        appendLine("Android process exit history")
        appendLine("Android=${Build.VERSION.RELEASE} Device=${Build.MODEL}")
        if (Build.VERSION.SDK_INT < 30) {
            appendLine("Unavailable: requires Android 11 or later.")
            return@buildString
        }
        val manager = context.getSystemService(ActivityManager::class.java)
        if (manager == null) {
            appendLine("Unavailable: ActivityManager not found.")
            return@buildString
        }
        appendLine("System reports low-memory kill reasons: ${ActivityManager.isLowMemoryKillReportSupported()}")
        val exits = manager.getHistoricalProcessExitReasons(context.packageName, 0, 12)
        if (exits.isEmpty()) appendLine("No recorded exits for this package. This does not rule out memory pressure.")
        for (e in exits) {
            appendLine("time=${Instant.ofEpochMilli(e.timestamp)} process=${e.processName} pid=${e.pid}")
            appendLine("reason=${reasonName(e.reason)} (${e.reason}) status=${e.status} importance=${e.importance} pss_kib=${e.pss} rss_kib=${e.rss}")
        }
        appendLine("PSS/RSS are last recorded samples, not peak memory. Missing or UNKNOWN reasons do not rule out a system kill.")
    }
}

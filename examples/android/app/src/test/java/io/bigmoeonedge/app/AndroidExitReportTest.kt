package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.AndroidExitReport
import org.junit.Assert.assertEquals
import org.junit.Test

class AndroidExitReportTest {
    @Test fun distinguishesMemorySignalAndNativeCrash() {
        assertEquals("LOW_MEMORY", AndroidExitReport.reasonName(3))
        assertEquals("SIGNALED", AndroidExitReport.reasonName(2))
        assertEquals("CRASH_NATIVE", AndroidExitReport.reasonName(5))
        assertEquals("ANR", AndroidExitReport.reasonName(6))
        assertEquals("UNRECOGNIZED", AndroidExitReport.reasonName(999))
    }
}

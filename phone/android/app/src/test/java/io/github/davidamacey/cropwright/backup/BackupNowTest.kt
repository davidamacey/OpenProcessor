package io.github.davidamacey.cropwright.backup

import android.app.job.JobScheduler
import android.content.Context
import androidx.work.WorkManager
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkObject
import io.mockk.unmockkObject
import io.mockk.verify
import org.junit.After
import org.junit.Before
import org.junit.Test

class BackupNowTest {
  private val context: Context = mockk()
  private val work: WorkManager = mockk(relaxed = true)
  private val jobs: JobScheduler = mockk(relaxed = true)

  @Before
  fun system() {
    mockkObject(WorkManager.Companion)
    every { WorkManager.getInstance(context) } returns work
    every { context.getSystemService(JobScheduler::class.java) } returns jobs
  }

  @After
  fun restore() = unmockkObject(WorkManager.Companion)

  @Test
  fun cancellingEndsTheExpeditedWork() {
    BackupNow.cancelAll(context, sdk = 33)

    verify { work.cancelUniqueWork(BackupNow.WORK_NAME) }
  }

  @Test
  fun cancellingEndsTheUserInitiatedJobToo() {
    BackupNow.cancelAll(context, sdk = 34)

    verify { work.cancelUniqueWork(BackupNow.WORK_NAME) }
    verify { jobs.cancel(BackupNow.JOB_ID) }
  }
}

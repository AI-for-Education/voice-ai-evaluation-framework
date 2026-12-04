package com.example.nemoasrdemo

import ai.onnxruntime.OrtEnvironment
import android.os.Build
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith

/** Test bridge only: model loading, features and decoding stay in the pinned engine. */
@RunWith(AndroidJUnit4::class)
class EmulatorInferenceTest {
    private fun sha256(input: InputStream): String = input.use {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(65536)
        while (true) {
            val count = it.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
        digest.digest().joinToString("") { byte -> "%02x".format(byte.toInt() and 255) }
    }

    @Test
    fun transcribeManifest() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val runName = InstrumentationRegistry.getArguments().getString("run_name")!!
        require(runName.matches(Regex("evaluation_[a-f0-9]+")))
        val runDir = File(context.filesDir, runName)
        val input = File(runDir, "manifest.jsonl")
        val initStart = SystemClock.elapsedRealtimeNanos()
        OnnxAsrEngine(context).use { engine ->
            val modelLoadMs = (SystemClock.elapsedRealtimeNanos() - initStart) / 1e6
            val model = File(context.filesDir, "asr/model.int8.onnx")
            val metadata = JSONObject()
                .put("display_name", "Virtual Android — real app test")
                .put("android_app_executed", true)
                .put("physical_device_validated", false)
                .put("api_level", Build.VERSION.SDK_INT)
                .put("android_release", Build.VERSION.RELEASE)
                .put("supported_abis", org.json.JSONArray(Build.SUPPORTED_ABIS.toList()))
                .put("hardware", Build.HARDWARE)
                .put("product", Build.PRODUCT)
                .put("fingerprint", Build.FINGERPRINT)
                .put("app_id", context.packageName)
                .put("app_version", context.packageManager.getPackageInfo(context.packageName, 0).versionName)
                .put("onnxruntime_version", OrtEnvironment.getEnvironment().getVersion())
                .put("model_sha256", sha256(model.inputStream()))
                .put("model_size_bytes", model.length())
                .put("vocab_sha256", sha256(context.assets.open("asr/tokens.txt")))
                .put("model_load_ms", modelLoadMs)
                .put("intra_op_threads", 1)
                .put("inter_op_threads", 1)
            File(runDir, "android_metadata.json").writeText(metadata.toString(2))
            File(runDir, "results.jsonl").bufferedWriter().use { output ->
                input.forEachLine { line ->
                    val item = JSONObject(line)
                    val filename = item.getString("filename")
                    require(filename.matches(Regex("[0-9]+\\.wav")))
                    val wavFile = File(runDir, filename)
                    val digest = sha256(wavFile.inputStream())
                    require(digest == item.getString("audio_sha256")) { "Input WAV checksum mismatch" }
                    val result = JSONObject()
                        .put("audio_filepath", item.getString("audio_filepath"))
                        .put("audio_sha256", digest)
                    val start = SystemClock.elapsedRealtimeNanos()
                    try {
                        val wave = SimpleWaveReader.read(wavFile.readBytes())
                        result.put("duration", wave.samples.size.toDouble() / wave.sampleRate)
                        result.put("pred_text", engine.transcribe(wave.samples, wave.sampleRate))
                    } catch (error: Exception) {
                        result.put("duration", item.getDouble("duration"))
                        result.put("pred_text", "")
                        result.put("error", error.toString())
                    }
                    result.put("android_inference_ms", (SystemClock.elapsedRealtimeNanos() - start) / 1e6)
                    output.write(result.toString())
                    output.newLine()
                    output.flush()
                }
            }
        }
    }
}

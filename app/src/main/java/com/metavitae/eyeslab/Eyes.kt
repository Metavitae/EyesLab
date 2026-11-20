package com.metavitae.eyeslab

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Reads the eyes from one upright camera picture.
 * The face finder is only used to find where each eye is; the EyeGaze engine then reads a 160x96 picture of each eye
 * (pupil position + which way the eye points). Same steps as the browser test page, so the learning there carries over.
 */
class Eyes(ctx: Context, private val log: (String) -> Unit) {
    private val face: FaceLandmarker
    // build 11: the finger too (same hand model file as Handloft, copied; Handloft itself untouched)
    private val hand: HandLandmarker
    var handOn = false
    var gazeOn = true
    private val env = OrtEnvironment.getEnvironment()
    private val gaze: OrtSession
    val engineNote: String
    private val eyeBmp = Bitmap.createBitmap(160, 96, Bitmap.Config.ARGB_8888)
    private val eyeCanvas = Canvas(eyeBmp)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val px = IntArray(160 * 96)
    private var lastTs = 0L
    private var turn = 0
    private var lastR = ""
    private var lastL = ""
    private var saved = 0
    private var savedAt = 0L
    var saveDir: File? = null

    init {
        fun opts(d: Delegate) = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("face_landmarker.task").setDelegate(d).build())
            .setRunningMode(RunningMode.VIDEO).setNumFaces(1)
            .setOutputFaceBlendshapes(true).setOutputFacialTransformationMatrixes(true).build()
        var faceNote = "GPU"
        face = try { FaceLandmarker.createFromOptions(ctx, opts(Delegate.GPU)) }
               catch (e: Exception) { faceNote = "CPU"; FaceLandmarker.createFromOptions(ctx, opts(Delegate.CPU)) }
        fun hopts(d: Delegate) = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").setDelegate(d).build())
            .setRunningMode(RunningMode.VIDEO).setNumHands(1).setMinHandDetectionConfidence(0.5f).build()
        hand = try { HandLandmarker.createFromOptions(ctx, hopts(Delegate.GPU)) } catch (e: Exception) { faceNote += ", hand CPU"; HandLandmarker.createFromOptions(ctx, hopts(Delegate.CPU)) }

        // the eye engine keeps its numbers in a second file next to it, so both are copied out of the APK once
        val dir = File(ctx.filesDir, "eyegaze").apply { mkdirs() }
        for (n in listOf("eyegaze.onnx", "eyegaze.data")) {
            val f = File(dir, n)
            if (!f.exists() || f.length() == 0L) ctx.assets.open(n).use { i -> f.outputStream().use { i.copyTo(it) } }
        }
        val path = File(dir, "eyegaze.onnx").absolutePath
        var note: String
        gaze = try {
            val o = OrtSession.SessionOptions().apply { setIntraOpNumThreads(1); addXnnpack(mapOf("intra_op_num_threads" to "4")) }
            note = "xnnpack4"; env.createSession(path, o)
        } catch (e: Exception) {
            note = "cpu4 (${e.message?.take(60)})"
            env.createSession(path, OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) })
        }
        engineNote = "face $faceNote, eyes $note"
    }

    /** a few silent runs on a grey picture: how long one eye takes on this phone */
    fun bench(): String {
        val buf = FloatBuffer.allocate(160 * 96).apply { while (hasRemaining()) put(0.5f); rewind() }
        val ts = (0 until 6).map { val t0 = SystemClock.elapsedRealtime(); runEye(buf); SystemClock.elapsedRealtime() - t0 }
        return ts.joinToString(",")
    }

    private fun runEye(buf: FloatBuffer): FloatArray {
        OnnxTensor.createTensor(env, buf, longArrayOf(1, 96, 160)).use { t ->
            gaze.run(mapOf("image" to t), setOf("landmarks", "gaze_pitchyaw")).use { r ->
                @Suppress("UNCHECKED_CAST") val lm = (r.get("landmarks").get().value as Array<Array<FloatArray>>)[0]
                @Suppress("UNCHECKED_CAST") val g = (r.get("gaze_pitchyaw").get().value as Array<FloatArray>)[0]
                // pitch, yaw, pupil minus eyeball centre (columns, rows) in the 80x48 map
                return floatArrayOf(g[0], g[1], lm[32][1] - lm[33][1], lm[32][0] - lm[33][0])
            }
        }
    }

    /** cut a 160x96 picture centred on the eye, corners level, 1.5 eye-widths across; grey + histogram-evened, like the training pictures */
    private fun readEye(img: Bitmap, ax: Float, ay: Float, bx: Float, by: Float, flip: Boolean): String {
        val cx = (ax + bx) / 2; val cy = (ay + by) / 2
        val w = hypot(bx - ax, by - ay) * 1.5f; val ang = Math.toDegrees(atan2((by - ay).toDouble(), (bx - ax).toDouble())).toFloat()
        val m = Matrix().apply {
            postTranslate(-cx, -cy); postRotate(-ang); postScale(160f / w, 160f / w); postTranslate(80f, 48f)
            if (flip) { postScale(-1f, 1f); postTranslate(160f, 0f) }
        }
        eyeCanvas.drawColor(0xFF000000.toInt()); eyeCanvas.drawBitmap(img, m, paint)
        eyeBmp.getPixels(px, 0, 160, 0, 0, 160, 96)
        val hist = IntArray(256); val g = IntArray(px.size)
        for (i in px.indices) { val p = px[i]; val v = (((p shr 16) and 255) * 299 + ((p shr 8) and 255) * 587 + (p and 255) * 114) / 1000; g[i] = v; hist[v]++ }
        var cdf = 0; var cmin = 0; val lut = FloatArray(256)
        for (i in 0 until 256) { cdf += hist[i]; if (cmin == 0 && cdf > 0) cmin = cdf; lut[i] = Math.round((cdf - cmin).toFloat() / maxOf(1, g.size - cmin) * 255f) / 255f }
        val buf = FloatBuffer.allocate(px.size); for (i in g.indices) { val e = lut[g[i]]; buf.put(e); val c = (e * 255).toInt(); px[i] = (0xFF shl 24) or (c shl 16) or (c shl 8) or c }; buf.rewind()
        eyeBmp.setPixels(px, 0, 160, 0, 0, 160, 96)
        val o = runEye(buf); val s = if (flip) -1f else 1f
        return """{"pitch":${o[0]},"yaw":${o[1] * s},"dx":${o[2] / 80f * s},"dy":${o[3] / 48f}}"""
    }

    /** one upright picture in, one line of facts out (the same names the page uses) */
    fun read(img: Bitmap): String {
        val ts = maxOf(lastTs + 1, SystemClock.uptimeMillis()); lastTs = ts
        val t0 = SystemClock.elapsedRealtime()
        val res = face.detectForVideo(BitmapImageBuilder(img).build(), ts)
        val tFace = SystemClock.elapsedRealtime() - t0
        // build 11: the index fingertip (only while a finger test runs), x not mirrored here
        var handJson = "null"; var tHand = 0L
        if (handOn) { val h0 = SystemClock.elapsedRealtime()
            val hr = try { hand.detectForVideo(BitmapImageBuilder(img).build(), ts) } catch (e: Exception) { null }
            tHand = SystemClock.elapsedRealtime() - h0
            hr?.landmarks()?.firstOrNull()?.let { h -> val sz = hypot(h[9].x() - h[0].x(), (h[9].y() - h[0].y()) * img.height / img.width.toFloat())
                // build 14: which fingers are straight, Handloft's rule copied read-only (tip-to-wrist / knuckle-to-wrist > 1.35); PEACE = victory = click
                fun dd(a: Int, b: Int) = hypot(h[a].x() - h[b].x(), h[a].y() - h[b].y()).let { xy -> kotlin.math.sqrt(xy * xy + (h[a].z() - h[b].z()).let { it * it }) }
                val ext = listOf(5 to 8, 9 to 12, 13 to 16, 17 to 20).map { (k, t) -> dd(0, t) / maxOf(1e-6f, dd(0, k)) > 1.35f }
                val sign = when { ext[0] && ext[1] && !ext[2] && !ext[3] -> "PEACE"; ext[0] && !ext[1] && !ext[2] && !ext[3] -> "POINT"; else -> "OTHER" }
                handJson = """{"x":${h[8].x()},"y":${h[8].y()},"size":$sz,"sign":"$sign"}""" } }
        val lm = res.faceLandmarks().firstOrNull() ?: return """{"ok":false,"msFace":$tFace,"hand":$handJson,"msHand":$tHand}"""
        val W = img.width.toFloat(); val H = img.height.toFloat()
        fun x(i: Int): Float = lm[i].x() * W
        fun y(i: Int): Float = lm[i].y() * H
        val t1 = SystemClock.elapsedRealtime()
        turn++
        val pair = savePairDue()     // build 6: now and then both eyes from the SAME picture, both saved, so the two cuts can be compared
        if (gazeOn && (pair || turn % 2 == 0 || lastR.isEmpty())) { lastR = readEye(img, x(33), y(33), x(133), y(133), false); if (pair) save("R") }     // person's right eye
        if (gazeOn && (pair || turn % 2 == 1 || lastL.isEmpty())) { lastL = readEye(img, x(362), y(362), x(263), y(263), true); if (pair) save("L") }   // person's left eye, mirrored like the training pictures
        val eR = lastR; val eL = lastL
        val tEyes = SystemClock.elapsedRealtime() - t1
        val bs = HashMap<String, Float>()
        res.faceBlendshapes().ifPresent { l -> l.firstOrNull()?.forEach { c -> bs[c.categoryName()] = c.score() } }
        val mat = res.facialTransformationMatrixes().map { it.firstOrNull() }.orElse(null)
        fun lid(u: Int, d: Int, a: Int, b: Int) = hypot(x(u) - x(d), y(u) - y(d)) / hypot(x(a) - x(b), y(a) - y(b))
        val roll = Math.toDegrees(atan2((y(263) - y(33)).toDouble(), (x(263) - x(33)).toDouble()))
        val span = hypot(lm[263].x() - lm[33].x(), (lm[263].y() - lm[33].y()) * H / W)
        return """{"ok":true,"eR":${eR.ifEmpty { "null" }},"eL":${eL.ifEmpty { "null" }},"bL":${bs["eyeBlinkLeft"] ?: 0f},"bR":${bs["eyeBlinkRight"] ?: 0f},""" +
            """"openR":${lid(159, 145, 33, 133)},"openL":${lid(386, 374, 362, 263)},"roll":$roll,""" +
            """"hx":${mat?.get(8) ?: 0f},"hy":${mat?.get(9) ?: 0f},"cx":${(lm[33].x() + lm[263].x()) / 2},"cy":${(lm[33].y() + lm[263].y()) / 2},""" +
            """"span":$span,"msFace":$tFace,"msEyes":$tEyes,"hand":$handJson,"msHand":$tHand}"""
    }

    /** 8 pairs of eye pictures (right + left from the same moment), exactly as the engine sees them, one pair every 4 s */
    private fun savePairDue(): Boolean {
        if (saveDir == null || saved >= 8) return false
        val now = SystemClock.elapsedRealtime(); if (now - savedAt < 4000) return false
        saved++; savedAt = now; return true
    }
    private fun save(which: String) {
        val d = saveDir ?: return
        val g = eyeBmp.copy(Bitmap.Config.ARGB_8888, false)
        try { File(d, "pair-$saved-$which.png").outputStream().use { g.compress(Bitmap.CompressFormat.PNG, 100, it) } } catch (e: Exception) {}
    }

    fun close() { face.close(); hand.close(); gaze.close() }
}

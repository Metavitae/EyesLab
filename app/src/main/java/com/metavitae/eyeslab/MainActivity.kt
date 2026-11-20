package com.metavitae.eyeslab

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Size
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.webkit.JavascriptInterface
import android.webkit.WebView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Eyes Lab: the test screens are a web page (same as the browser test), the eye reading runs natively on the phone.
 * Log + learning memory are files in /sdcard/Android/data/com.metavitae.eyeslab/files/ (log.jsonl, mem.json).
 */
class MainActivity : ComponentActivity() {
    private lateinit var web: WebView
    private val main = Handler(Looper.getMainLooper())
    private val exec = Executors.newSingleThreadExecutor()
    private var eyes: Eyes? = null
    private var tts: TextToSpeech? = null
    private var camOn = false
    private val files by lazy { getExternalFilesDir(null)!! }
    private val askCam = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok -> if (ok) startCamera() else js("onNative('nocamera')") }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(b: Bundle?) {
        super.onCreate(b)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        web = WebView(this)
        setContentView(web)
        window.insetsController?.let { it.hide(WindowInsets.Type.systemBars()); it.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE }
        web.settings.javaScriptEnabled = true
        web.settings.mediaPlaybackRequiresUserGesture = false
        web.settings.allowFileAccess = true
        web.addJavascriptInterface(Bridge(), "HL")
        web.loadUrl("file:///android_asset/www/index.html")
        tts = TextToSpeech(this) { s -> if (s == TextToSpeech.SUCCESS) tts?.language = Locale.US }
        // load the engines in the background, then time one eye silently (logged, no camera)
        exec.execute {
            try {
                val e = Eyes(this) { appendLog(it) }; e.saveDir = File(files, "eyes").apply { mkdirs() }; eyes = e
                val bench = e.bench()
                appendLog("""{"type":"engines","note":"${e.engineNote}","benchEyeMs":"$bench"}""")
                js("onNative('ready')")
            } catch (t: Throwable) {
                Log.e("EyesLab", "engines", t)
                appendLog("""{"type":"engine_fail","e":${q(t.toString())}}"""); js("onNative('enginefail')")
            }
        }
    }

    private fun q(s: String) = "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ") + "\""
    private fun js(code: String) = main.post { web.evaluateJavascript(code, null) }
    @Synchronized private fun appendLog(line: String) { File(files, "log.jsonl").appendText(line + "\n") }

    private fun startCamera() {
        if (camOn) return; camOn = true
        val fut = ProcessCameraProvider.getInstance(this)
        fut.addListener({
            val provider = fut.get(); provider.unbindAll()
            val sel = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(ResolutionStrategy(Size(1280, 960), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build()
            val analysis = ImageAnalysis.Builder().setResolutionSelector(sel)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build()
            var said = false
            analysis.setAnalyzer(exec) { proxy ->
                val e = eyes
                if (e == null) { proxy.close(); return@setAnalyzer }
                val bmp = proxy.toBitmap(); val rot = proxy.imageInfo.rotationDegrees; proxy.close()
                val k = minOf(1f, 1280f / maxOf(bmp.width, bmp.height))   // big camera pictures shrunk to at most 1280 px
                val up = if (rot == 0 && k == 1f) bmp else Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postScale(k, k); postRotate(rot.toFloat()) }, true)
                if (!said) { said = true; appendLog("""{"type":"camera","size":"${bmp.width}x${bmp.height}","rot":$rot}""") }
                val line = try { e.read(up) } catch (t: Throwable) { """{"ok":false,"err":${q(t.toString())}}""" }
                js("onEyes($line)")
            }
            try { provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, analysis) }
            catch (t: Exception) { appendLog("""{"type":"camera_fail","e":${q(t.toString())}}""") }
        }, mainExecutor)
    }

    inner class Bridge {
        @JavascriptInterface fun log(lines: String) { appendLog(lines.trimEnd()) }
        @JavascriptInterface fun loadMem(): String = File(files, "mem.json").let { if (it.exists()) it.readText() else "" }
        @JavascriptInterface fun saveMem(json: String) { val t = File(files, "mem.json.tmp"); t.writeText(json); t.renameTo(File(files, "mem.json")) }
        @JavascriptInterface fun hand(on: Boolean) { eyes?.handOn = on }
        /** build 14: the eye-angle model off while the finger aims (winks come from the face reader), so the hand is read about twice as often */
        @JavascriptInterface fun gaze(on: Boolean) { eyes?.gazeOn = on }
        /** battery temperature in °C (build 11: heat while hand + eyes run together) */
        @JavascriptInterface fun temp(): Float = (registerReceiver(null, android.content.IntentFilter(android.content.Intent.ACTION_BATTERY_CHANGED))?.getIntExtra(android.os.BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f
        @JavascriptInterface fun speak(text: String) { tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "s") }
        @JavascriptInterface fun start() { main.post {
            if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera() else askCam.launch(Manifest.permission.CAMERA) } }
    }

    override fun onDestroy() { super.onDestroy(); tts?.shutdown(); exec.execute { eyes?.close() } }
}

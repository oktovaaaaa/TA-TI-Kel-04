import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

List<CameraDescription> cameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    cameras = await availableCameras();
  } catch (e) {
    debugPrint("Inisialisasi kamera awal: $e");
  }
  runApp(const FaceAntiSpoofingApp());
}

class FaceAntiSpoofingApp extends StatelessWidget {
  const FaceAntiSpoofingApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Face Anti-Spoofing',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.light,
        scaffoldBackgroundColor: const Color(0xFFFAFAFC),
        colorScheme: const ColorScheme.light(
          primary: Color(0xFF1D61E7),
          secondary: Color(0xFF16A34A),
          error: Color(0xFFDC2626),
          surface: Colors.white,
        ),
        useMaterial3: true,
      ),
      home: const FaceAntiSpoofingHomeScreen(),
    );
  }
}

class ScanHistoryItem {
  final DateTime time;
  final String label;
  final bool isLive;
  final bool faceDetected;
  final double confLive;
  final double confSpoof;
  final double latencyMs;
  final String source; // "Live" atau "Foto"

  ScanHistoryItem({
    required this.time,
    required this.label,
    required this.isLive,
    required this.faceDetected,
    required this.confLive,
    required this.confSpoof,
    required this.latencyMs,
    required this.source,
  });
}

class FaceAntiSpoofingHomeScreen extends StatefulWidget {
  const FaceAntiSpoofingHomeScreen({super.key});

  @override
  State<FaceAntiSpoofingHomeScreen> createState() =>
      _FaceAntiSpoofingHomeScreenState();
}

class _FaceAntiSpoofingHomeScreenState
    extends State<FaceAntiSpoofingHomeScreen> {
  static const String _serverUrl =
      "https://gnome-portraits-college-modified.trycloudflare.com";

  CameraController? _cameraController;
  int _selectedCameraIndex = 0;
  bool _isCameraReady = false;
  bool _isStreaming = false;
  bool _isMlKitBusy = false;
  bool _isSendingServer = false;
  bool _isLiveMode = true;
  int _currentTab = 0; // 0: Beranda, 1: Kamera, 2: Riwayat, 3: Profil

  DateTime _lastServerCall = DateTime.fromMillisecondsSinceEpoch(0);
  Timer? _fallbackTimer;
  Map<String, dynamic>? _scanResult;
  List<double>? _faceBox; // [x1, y1, x2, y2]
  Size? _boxImageSize;
  File? _pickedImage;

  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      performanceMode: FaceDetectorMode.fast,
      enableTracking: true,
      minFaceSize: 0.12,
    ),
  );

  final List<ScanHistoryItem> _history = [];
  final ImagePicker _picker = ImagePicker();

  bool get _isFrontCamera =>
      cameras.isNotEmpty &&
      _selectedCameraIndex < cameras.length &&
      cameras[_selectedCameraIndex].lensDirection == CameraLensDirection.front;

  void _onTabSelected(int idx) {
    setState(() => _currentTab = idx);
    if (idx == 1) {
      if (!_isCameraReady) {
        _initCamera();
      } else if (_isLiveMode && !_isStreaming) {
        _startStream();
      }
    } else {
      _stopStream();
    }
  }

  Future<void> _initCamera() async {
    try {
      if (cameras.isEmpty) {
        cameras = await availableCameras();
      }
      if (cameras.isNotEmpty) {
        int frontCam = cameras.indexWhere(
          (c) => c.lensDirection == CameraLensDirection.front,
        );
        _selectedCameraIndex = frontCam != -1 ? frontCam : 0;
        await _startCamera(_selectedCameraIndex);
      } else {
        if (mounted) setState(() => _isCameraReady = false);
      }
    } catch (e) {
      debugPrint("Gagal load camera: $e");
      if (mounted) setState(() => _isCameraReady = false);
    }
  }

  Future<void> _startCamera(int index) async {
    if (cameras.isEmpty || index >= cameras.length) return;

    await _stopStream();
    if (_cameraController != null) {
      await _cameraController!.dispose();
      _cameraController = null;
    }

    // Coba ResolutionPreset.medium lalu fallback ke low (tanpa memaksa nv21
    // karena _yuv420ToNv21() sudah mengonversi YUV_420_888 -> NV21 otomatis
    // dan webcam emulator menolak format nv21 langsung di CameraX).
    for (final preset in [ResolutionPreset.medium, ResolutionPreset.low]) {
      final controller = CameraController(
        cameras[index],
        preset,
        enableAudio: false,
      );
      try {
        await controller.initialize();
        if (!mounted) {
          await controller.dispose();
          return;
        }
        setState(() {
          _cameraController = controller;
          _isCameraReady = true;
        });
        if (_currentTab == 1 && _isLiveMode) {
          await _startStream();
        }
        return;
      } catch (e) {
        debugPrint("Error initialize camera ($preset): $e");
        await controller.dispose();
      }
    }
    if (mounted) setState(() => _isCameraReady = false);
  }

  Future<void> _startStream() async {
    if (_cameraController == null ||
        !_cameraController!.value.isInitialized ||
        _isStreaming) {
      return;
    }
    _fallbackTimer?.cancel();
    try {
      _isStreaming = true;
      await _cameraController!.startImageStream(_processCameraImage);
    } catch (e) {
      _isStreaming = false;
      debugPrint(
        "Stream tidak didukung kamera ini, re-init preview & pakai fallback ML Kit: $e",
      );
      // CameraX unbind preview saat startImageStream gagal di emulator -> re-init tanpa stream
      try {
        final cam = cameras[_selectedCameraIndex];
        await _cameraController?.dispose();
        final fresh = CameraController(
          cam,
          ResolutionPreset.medium,
          enableAudio: false,
        );
        await fresh.initialize();
        if (mounted) {
          setState(() {
            _cameraController = fresh;
            _isCameraReady = true;
          });
        }
      } catch (reErr) {
        debugPrint("Re-init preview fallback gagal: $reErr");
      }
      _startFallbackLoop();
    }
  }

  void _startFallbackLoop() {
    _fallbackTimer?.cancel();
    _fallbackTimer = Timer.periodic(const Duration(milliseconds: 900), (
      _,
    ) async {
      if (!mounted || !_isLiveMode || _currentTab != 1 || _isSendingServer) {
        return;
      }
      if (_cameraController == null ||
          !_cameraController!.value.isInitialized) {
        return;
      }
      _isSendingServer = true;
      try {
        final XFile pic = await _cameraController!.takePicture().timeout(
          const Duration(seconds: 4),
        );
        final file = File(pic.path);
        // Cek wajah dulu di HP pakai ML Kit (fromFilePath 100% didukung semua kamera)
        final inputImage = InputImage.fromFilePath(pic.path);
        final faces = await _faceDetector.processImage(inputImage);
        if (!mounted || !_isLiveMode || _currentTab != 1) return;

        if (faces.isEmpty) {
          if (_faceBox != null || _scanResult != null) {
            setState(() {
              _faceBox = null;
              _scanResult = null;
            });
          }
          return;
        }

        final bytes = await file.readAsBytes();
        final decoded = await decodeImageFromList(bytes);
        final imgSize = Size(
          decoded.width.toDouble(),
          decoded.height.toDouble(),
        );
        final face = faces.reduce(
          (a, b) =>
              (a.boundingBox.width * a.boundingBox.height) >=
                  (b.boundingBox.width * b.boundingBox.height)
              ? a
              : b,
        );
        final r = face.boundingBox;
        setState(() {
          _faceBox = [r.left, r.top, r.right, r.bottom];
          _boxImageSize = imgSize;
        });

        await _sendImageToServer(file, source: "Live", silent: true);
      } catch (e) {
        debugPrint("Fallback live error: $e");
      } finally {
        _isSendingServer = false;
      }
    });
  }

  Future<void> _stopStream() async {
    _fallbackTimer?.cancel();
    if (_cameraController == null || !_isStreaming) return;
    try {
      _isStreaming = false;
      await _cameraController!.stopImageStream();
    } catch (e) {
      debugPrint("Gagal stop stream: $e");
    }
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (!_isLiveMode || _currentTab != 1 || _isMlKitBusy) return;
    _isMlKitBusy = true;

    try {
      final inputImage = _cameraImageToInputImage(image);
      if (inputImage == null) {
        _isMlKitBusy = false;
        return;
      }

      final faces = await _faceDetector.processImage(inputImage);
      if (!mounted || !_isLiveMode || _currentTab != 1) {
        _isMlKitBusy = false;
        return;
      }

      if (faces.isEmpty) {
        // Tidak ada wajah: hapus kotak dan jangan kirim ke server!
        if (_faceBox != null || _scanResult != null) {
          setState(() {
            _faceBox = null;
            _scanResult = null;
          });
        }
      } else {
        // Pilih wajah terbesar
        final face = faces.reduce(
          (a, b) =>
              (a.boundingBox.width * a.boundingBox.height) >=
                  (b.boundingBox.width * b.boundingBox.height)
              ? a
              : b,
        );

        final rect = face.boundingBox;
        final rot = cameras[_selectedCameraIndex].sensorOrientation;
        final bool rotated = rot == 90 || rot == 270;
        final Size imgSize = rotated
            ? Size(image.height.toDouble(), image.width.toDouble())
            : Size(image.width.toDouble(), image.height.toDouble());

        setState(() {
          _faceBox = [rect.left, rect.top, rect.right, rect.bottom];
          _boxImageSize = imgSize;
        });

        // Kirim ke server H3 setiap ~1.2 detik selama wajah terdeteksi
        final now = DateTime.now();
        if (!_isSendingServer &&
            now.difference(_lastServerCall).inMilliseconds >= 1200) {
          _lastServerCall = now;
          _captureAndVerifyLive();
        }
      }
    } catch (e) {
      debugPrint("ML Kit error: $e");
    } finally {
      _isMlKitBusy = false;
    }
  }

  InputImage? _cameraImageToInputImage(CameraImage image) {
    if (cameras.isEmpty || _selectedCameraIndex >= cameras.length) return null;
    final sensorOrientation = cameras[_selectedCameraIndex].sensorOrientation;
    final rotation =
        InputImageRotationValue.fromRawValue(sensorOrientation) ??
        InputImageRotation.rotation0deg;

    // Android: ML Kit hanya menerima NV21; konversi otomatis jika kamera mengirim YUV_420_888 (3 planes)
    if (Platform.isAndroid) {
      final Uint8List nv21Bytes;
      final int bytesPerRow;
      if (image.planes.length == 1) {
        nv21Bytes = image.planes.first.bytes;
        bytesPerRow = image.planes.first.bytesPerRow;
      } else if (image.planes.length == 3) {
        nv21Bytes = _yuv420ToNv21(image);
        bytesPerRow = image.width;
      } else {
        return null;
      }
      return InputImage.fromBytes(
        bytes: nv21Bytes,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: InputImageFormat.nv21,
          bytesPerRow: bytesPerRow,
        ),
      );
    }

    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (format == null) return null;
    final WriteBuffer allBytes = WriteBuffer();
    for (final plane in image.planes) {
      allBytes.putUint8List(plane.bytes);
    }
    return InputImage.fromBytes(
      bytes: allBytes.done().buffer.asUint8List(),
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Uint8List _yuv420ToNv21(CameraImage image) {
    final int width = image.width;
    final int height = image.height;
    final int ySize = width * height;
    final int uvSize = width * height ~/ 2;
    final nv21 = Uint8List(ySize + uvSize);

    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];

    // Salin plane Y (memperhitungkan rowStride)
    int dst = 0;
    for (int row = 0; row < height; row++) {
      final int srcRow = row * yPlane.bytesPerRow;
      nv21.setRange(dst, dst + width, yPlane.bytes, srcRow);
      dst += width;
    }

    // Interleave V dan U menjadi format NV21 (VUVU...)
    final int uvHeight = height ~/ 2;
    final int uvWidth = width ~/ 2;
    final int uPixelStride = uPlane.bytesPerPixel ?? 1;
    final int vPixelStride = vPlane.bytesPerPixel ?? 1;
    for (int row = 0; row < uvHeight; row++) {
      final int uRow = row * uPlane.bytesPerRow;
      final int vRow = row * vPlane.bytesPerRow;
      for (int col = 0; col < uvWidth; col++) {
        nv21[dst++] = vPlane.bytes[vRow + col * vPixelStride];
        nv21[dst++] = uPlane.bytes[uRow + col * uPixelStride];
      }
    }
    return nv21;
  }

  Future<void> _captureAndVerifyLive() async {
    if (_isSendingServer ||
        _cameraController == null ||
        !_cameraController!.value.isInitialized) {
      return;
    }
    _isSendingServer = true;
    try {
      await _stopStream();
      final XFile pic = await _cameraController!.takePicture().timeout(
        const Duration(seconds: 4),
      );
      if (mounted && _currentTab == 1 && _isLiveMode) {
        await _startStream();
      }
      await _sendImageToServer(File(pic.path), source: "Live", silent: true);
    } catch (e) {
      debugPrint("Live verify error: $e");
      if (mounted && _currentTab == 1 && _isLiveMode) {
        await _startStream();
      }
    } finally {
      _isSendingServer = false;
    }
  }

  Future<void> _switchCamera() async {
    if (cameras.length < 2) {
      _showSnackbar("Hanya tersedia 1 kamera pada perangkat ini.");
      return;
    }
    _selectedCameraIndex = (_selectedCameraIndex + 1) % cameras.length;
    setState(() {
      _faceBox = null;
      _scanResult = null;
    });
    await _startCamera(_selectedCameraIndex);
  }

  Future<void> _pickFromGallery() async {
    if (_isSendingServer && !_isLiveMode) return;

    final XFile? image = await _picker.pickImage(source: ImageSource.gallery);
    if (image == null) return;

    await _stopStream();
    final file = File(image.path);
    setState(() {
      _currentTab = 1;
      _isLiveMode = false;
      _pickedImage = file;
      _isSendingServer = true;
      _scanResult = null;
      _faceBox = null;
    });

    await _sendImageToServer(file, source: "Foto", silent: false);
    if (mounted) setState(() => _isSendingServer = false);
  }

  void _backToLiveMode() {
    setState(() {
      _isLiveMode = true;
      _pickedImage = null;
      _scanResult = null;
      _faceBox = null;
    });
    if (!_isCameraReady) {
      _initCamera();
    } else {
      _startStream();
    }
  }

  double _toPct(dynamic v) {
    final d = (v as num?)?.toDouble() ?? 0.0;
    return d <= 1.0 ? d * 100.0 : d;
  }

  Future<void> _sendImageToServer(
    File file, {
    required String source,
    bool silent = false,
  }) async {
    try {
      Size? imgSize;
      if (source == "Foto") {
        final bytes = await file.readAsBytes();
        final decoded = await decodeImageFromList(bytes);
        imgSize = Size(decoded.width.toDouble(), decoded.height.toDouble());
      }

      var request = http.MultipartRequest(
        "POST",
        Uri.parse("$_serverUrl/predict"),
      );
      request.files.add(await http.MultipartFile.fromPath("image", file.path));

      var streamedResponse = await request.send().timeout(
        const Duration(seconds: 10),
      );
      var response = await http.Response.fromStream(streamedResponse);

      if (response.statusCode == 200) {
        final data = json.decode(response.body) as Map<String, dynamic>;
        final String prediction = data["prediction"] ?? "";
        final bool faceDetected =
            data["face_detected"] ?? (prediction != "NO_FACE");
        final bool isLive = data["is_live"] ?? false;
        final double confLive = _toPct(data["confidence_live"]);
        final double confSpoof = _toPct(data["confidence_spoof"]);
        final double latency = (data["latency_ms"] as num?)?.toDouble() ?? 0.0;

        if (mounted) {
          setState(() {
            _scanResult = data;
            // Untuk mode Foto, pakai box dari server YuNet
            if (source == "Foto" &&
                faceDetected &&
                data["box"] is List &&
                (data["box"] as List).length == 4 &&
                imgSize != null) {
              _faceBox = (data["box"] as List)
                  .map((e) => (e as num).toDouble())
                  .toList();
              _boxImageSize = imgSize;
            }
            if (faceDetected || source == "Foto") {
              _history.insert(
                0,
                ScanHistoryItem(
                  time: DateTime.now(),
                  label: !faceDetected
                      ? "TIDAK ADA WAJAH"
                      : (isLive ? "LIVE (ASLI)" : "SPOOF (PALSU)"),
                  isLive: isLive,
                  faceDetected: faceDetected,
                  confLive: confLive,
                  confSpoof: confSpoof,
                  latencyMs: latency,
                  source: source,
                ),
              );
              if (_history.length > 30) _history.removeLast();
            }
          });
        }
      } else {
        if (!silent) {
          _showSnackbar("Gagal memproses gambar (kode ${response.statusCode})");
        }
      }
    } catch (e) {
      if (!silent) {
        _showSnackbar("Koneksi gagal. Pastikan jaringan aktif.");
      }
    }
  }

  void _showSnackbar(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), duration: const Duration(seconds: 3)),
    );
  }

  @override
  void dispose() {
    _stopStream();
    _cameraController?.dispose();
    _faceDetector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFFFAFAFC),
      body: SafeArea(
        child: IndexedStack(
          index: _currentTab,
          children: [
            _buildBerandaTab(),
            _buildKameraTab(),
            _buildRiwayatTab(),
            _buildProfilTab(),
          ],
        ),
      ),
      bottomNavigationBar: _buildBottomNav(),
    );
  }

  // ============================================================
  // TAB 0: BERANDA
  // ============================================================
  Widget _buildBerandaTab() {
    final last = _history.isNotEmpty ? _history.first : null;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const SizedBox(height: 16),
          const Text(
            "Beranda",
            style: TextStyle(
              fontSize: 26,
              fontWeight: FontWeight.w800,
              color: Color(0xFF111827),
            ),
          ),
          const SizedBox(height: 2),
          const Text(
            "Deteksi Keaslian Wajah (Live vs Spoof)",
            style: TextStyle(fontSize: 13.5, color: Color(0xFF6B7280)),
          ),
          const SizedBox(height: 24),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(22),
            decoration: BoxDecoration(
              gradient: const LinearGradient(
                colors: [Color(0xFF1D61E7), Color(0xFF3B82F6)],
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
              ),
              borderRadius: BorderRadius.circular(22),
              boxShadow: [
                BoxShadow(
                  color: const Color(0xFF1D61E7).withValues(alpha: 0.28),
                  blurRadius: 16,
                  offset: const Offset(0, 8),
                ),
              ],
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  "Face Anti-Spoofing",
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 21,
                    fontWeight: FontWeight.w800,
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  "Buka menu Kamera untuk deteksi wajah secara realtime, atau pilih Input Foto dari galeri.",
                  style: TextStyle(
                    color: Colors.white.withValues(alpha: 0.9),
                    fontSize: 13,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 18),
                Row(
                  children: [
                    Expanded(
                      child: ElevatedButton.icon(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: Colors.white,
                          foregroundColor: const Color(0xFF1D61E7),
                          padding: const EdgeInsets.symmetric(vertical: 13),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: () {
                          _backToLiveMode();
                          _onTabSelected(1);
                        },
                        icon: const Icon(Icons.videocam_rounded, size: 20),
                        label: const Text(
                          "Buka Kamera",
                          style: TextStyle(fontWeight: FontWeight.w700),
                        ),
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: OutlinedButton.icon(
                        style: OutlinedButton.styleFrom(
                          foregroundColor: Colors.white,
                          side: const BorderSide(color: Colors.white70),
                          padding: const EdgeInsets.symmetric(vertical: 13),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: _pickFromGallery,
                        icon: const Icon(
                          Icons.photo_library_outlined,
                          size: 20,
                        ),
                        label: const Text(
                          "Input Foto",
                          style: TextStyle(fontWeight: FontWeight.w700),
                        ),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),

          const SizedBox(height: 24),
          const Text(
            "Deteksi Terakhir",
            style: TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w700,
              color: Color(0xFF111827),
            ),
          ),
          const SizedBox(height: 10),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: const Color(0xFFE5E7EB)),
            ),
            child: last == null
                ? const Text(
                    "Belum ada riwayat deteksi. Pilih Buka Kamera untuk memulai deteksi realtime.",
                    style: TextStyle(fontSize: 13, color: Color(0xFF6B7280)),
                  )
                : Row(
                    children: [
                      Icon(
                        last.isLive
                            ? Icons.verified_user_rounded
                            : Icons.gpp_bad_rounded,
                        color: last.isLive
                            ? const Color(0xFF16A34A)
                            : const Color(0xFFDC2626),
                        size: 32,
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              last.label,
                              style: TextStyle(
                                fontWeight: FontWeight.w700,
                                color: last.isLive
                                    ? const Color(0xFF16A34A)
                                    : const Color(0xFFDC2626),
                              ),
                            ),
                            Text(
                              "Live ${last.confLive.toStringAsFixed(1)}% · Spoof ${last.confSpoof.toStringAsFixed(1)}% · ${last.source}",
                              style: const TextStyle(
                                fontSize: 12,
                                color: Color(0xFF6B7280),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
          ),
        ],
      ),
    );
  }

  // ============================================================
  // TAB 1: KAMERA (ON-DEVICE ML KIT TRACKING + SERVER H3 VERIFY)
  // ============================================================
  Widget _buildKameraTab() {
    final data = _scanResult;
    final String prediction = data?["prediction"] ?? "";
    final bool hasResult = data != null;
    final bool faceDetected =
        data?["face_detected"] ?? (prediction != "NO_FACE");
    final bool isLive = data?["is_live"] ?? false;
    final double confLive = _toPct(data?["confidence_live"]);
    final double confSpoof = _toPct(data?["confidence_spoof"]);
    final double latency = (data?["latency_ms"] as num?)?.toDouble() ?? 0.0;

    String titleText = "Scan Wajah Anda";
    Color titleColor = const Color(0xFF111827);
    String subtitleText = "Arahkan wajah ke kamera untuk deteksi realtime";

    if (_isLiveMode && _faceBox == null) {
      titleText = "Scan Wajah Anda";
      titleColor = const Color(0xFF111827);
      subtitleText = "Menunggu wajah terdeteksi...";
    } else if (hasResult) {
      if (!faceDetected || prediction == "NO_FACE") {
        titleText = "Wajah Tidak Terdeteksi";
        titleColor = const Color(0xFFD97706);
        subtitleText = "Arahkan wajah Anda ke depan kamera";
      } else if (isLive) {
        titleText = "Wajah Asli (LIVE)";
        titleColor = const Color(0xFF16A34A);
        subtitleText =
            "Live ${confLive.toStringAsFixed(1)}% · Spoof ${confSpoof.toStringAsFixed(1)}% · ${latency.toStringAsFixed(0)} ms";
      } else {
        titleText = "Terdeteksi Spoof";
        titleColor = const Color(0xFFDC2626);
        subtitleText =
            "Spoof ${confSpoof.toStringAsFixed(1)}% · Live ${confLive.toStringAsFixed(1)}% · ${latency.toStringAsFixed(0)} ms";
      }
    }

    final Color boxColor = !hasResult
        ? const Color(0xFF1D61E7)
        : (isLive ? const Color(0xFF22C55E) : const Color(0xFFEF4444));
    final String boxLabel = !hasResult
        ? "Mendeteksi..."
        : (isLive
              ? "LIVE ${confLive.toStringAsFixed(1)}%"
              : "SPOOF ${confSpoof.toStringAsFixed(1)}%");

    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 22),
      child: Column(
        children: [
          const SizedBox(height: 14),
          const Align(
            alignment: Alignment.centerLeft,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  "Face Anti-Spoofing",
                  style: TextStyle(
                    fontSize: 26,
                    fontWeight: FontWeight.w800,
                    color: Color(0xFF111827),
                    letterSpacing: -0.3,
                  ),
                ),
                SizedBox(height: 2),
                Text(
                  "Deteksi keaslian wajah secara realtime",
                  style: TextStyle(fontSize: 13.5, color: Color(0xFF6B7280)),
                ),
              ],
            ),
          ),

          const SizedBox(height: 16),

          Expanded(
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color: const Color(0xFFE5E7EB),
                borderRadius: BorderRadius.circular(28),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withValues(alpha: 0.06),
                    blurRadius: 18,
                    offset: const Offset(0, 6),
                  ),
                ],
              ),
              clipBehavior: Clip.antiAlias,
              child: Stack(
                fit: StackFit.expand,
                children: [
                  if (!_isLiveMode && _pickedImage != null)
                    Image.file(_pickedImage!, fit: BoxFit.cover)
                  else if (_isCameraReady && _cameraController != null)
                    FittedBox(
                      fit: BoxFit.cover,
                      child: SizedBox(
                        width:
                            _cameraController!.value.previewSize?.height ?? 480,
                        height:
                            _cameraController!.value.previewSize?.width ?? 640,
                        child: AspectRatio(
                          aspectRatio: 1 / _cameraController!.value.aspectRatio,
                          child: CameraPreview(_cameraController!),
                        ),
                      ),
                    )
                  else
                    const Center(
                      child: CircularProgressIndicator(
                        color: Color(0xFF1D61E7),
                      ),
                    ),

                  // Kotak Mengikuti Wajah Secara Realtime (ML Kit on-device)
                  if (_faceBox != null && _boxImageSize != null)
                    IgnorePointer(
                      child: CustomPaint(
                        painter: _FaceBoxPainter(
                          box: _faceBox!,
                          imageSize: _boxImageSize!,
                          color: boxColor,
                          label: boxLabel,
                          mirrorX: _isLiveMode && _isFrontCamera,
                        ),
                      ),
                    ),

                  Positioned(
                    top: 12,
                    right: 12,
                    child: !_isLiveMode
                        ? TextButton.icon(
                            style: TextButton.styleFrom(
                              backgroundColor: Colors.black.withValues(
                                alpha: 0.55,
                              ),
                              foregroundColor: Colors.white,
                              padding: const EdgeInsets.symmetric(
                                horizontal: 12,
                                vertical: 6,
                              ),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(20),
                              ),
                            ),
                            onPressed: _backToLiveMode,
                            icon: const Icon(Icons.videocam_rounded, size: 16),
                            label: const Text(
                              "Kamera",
                              style: TextStyle(fontSize: 12),
                            ),
                          )
                        : IconButton(
                            style: IconButton.styleFrom(
                              backgroundColor: Colors.black.withValues(
                                alpha: 0.35,
                              ),
                              foregroundColor: Colors.white,
                            ),
                            icon: const Icon(
                              Icons.cameraswitch_outlined,
                              size: 20,
                            ),
                            onPressed: _switchCamera,
                            tooltip: "Ganti Kamera",
                          ),
                  ),

                  if (_isSendingServer && !_isLiveMode)
                    Positioned(
                      bottom: 14,
                      left: 0,
                      right: 0,
                      child: Center(
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 7,
                          ),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.55),
                            borderRadius: BorderRadius.circular(20),
                          ),
                          child: const Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              SizedBox(
                                width: 13,
                                height: 13,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: Colors.white,
                                ),
                              ),
                              SizedBox(width: 8),
                              Text(
                                "Mendeteksi foto...",
                                style: TextStyle(
                                  color: Colors.white,
                                  fontSize: 12,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),

          const SizedBox(height: 20),

          Text(
            titleText,
            textAlign: TextAlign.center,
            style: TextStyle(
              fontSize: 24,
              fontWeight: FontWeight.w800,
              color: titleColor,
              letterSpacing: -0.3,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            subtitleText,
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 13.5, color: Color(0xFF6B7280)),
          ),

          const SizedBox(height: 20),

          SizedBox(
            width: double.infinity,
            height: 56,
            child: ElevatedButton.icon(
              style: ElevatedButton.styleFrom(
                backgroundColor: const Color(0xFF1D61E7),
                foregroundColor: Colors.white,
                elevation: 6,
                shadowColor: const Color(0xFF1D61E7).withValues(alpha: 0.4),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(18),
                ),
              ),
              onPressed: _pickFromGallery,
              icon: const Icon(Icons.photo_library_outlined, size: 22),
              label: const Text(
                "Input Foto",
                style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
              ),
            ),
          ),

          const SizedBox(height: 18),
        ],
      ),
    );
  }

  // ============================================================
  // TAB 2: RIWAYAT
  // ============================================================
  Widget _buildRiwayatTab() {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const SizedBox(height: 16),
          const Text(
            "Riwayat",
            style: TextStyle(
              fontSize: 26,
              fontWeight: FontWeight.w800,
              color: Color(0xFF111827),
            ),
          ),
          const SizedBox(height: 4),
          const Text(
            "Catatan deteksi wajah sesi ini",
            style: TextStyle(fontSize: 13.5, color: Color(0xFF6B7280)),
          ),
          const SizedBox(height: 16),
          Expanded(
            child: _history.isEmpty
                ? const Center(
                    child: Text(
                      "Belum ada riwayat deteksi.",
                      style: TextStyle(color: Color(0xFF9CA3AF)),
                    ),
                  )
                : ListView.separated(
                    itemCount: _history.length,
                    separatorBuilder: (_, _) => const SizedBox(height: 10),
                    itemBuilder: (_, i) {
                      final item = _history[i];
                      final Color c = !item.faceDetected
                          ? const Color(0xFFD97706)
                          : (item.isLive
                                ? const Color(0xFF16A34A)
                                : const Color(0xFFDC2626));
                      final hh = item.time.hour.toString().padLeft(2, '0');
                      final mm = item.time.minute.toString().padLeft(2, '0');
                      final ss = item.time.second.toString().padLeft(2, '0');
                      return Container(
                        padding: const EdgeInsets.all(14),
                        decoration: BoxDecoration(
                          color: Colors.white,
                          borderRadius: BorderRadius.circular(14),
                          border: Border.all(color: const Color(0xFFE5E7EB)),
                        ),
                        child: Row(
                          children: [
                            CircleAvatar(
                              radius: 20,
                              backgroundColor: c.withValues(alpha: 0.12),
                              child: Icon(
                                !item.faceDetected
                                    ? Icons.person_off_outlined
                                    : (item.isLive
                                          ? Icons.verified_user_outlined
                                          : Icons.gpp_bad_outlined),
                                color: c,
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    item.label,
                                    style: TextStyle(
                                      fontWeight: FontWeight.w700,
                                      color: c,
                                      fontSize: 14.5,
                                    ),
                                  ),
                                  const SizedBox(height: 2),
                                  Text(
                                    "Live ${item.confLive.toStringAsFixed(1)}% · Spoof ${item.confSpoof.toStringAsFixed(1)}% · ${item.source}",
                                    style: const TextStyle(
                                      fontSize: 12,
                                      color: Color(0xFF6B7280),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            Text(
                              "$hh:$mm:$ss",
                              style: const TextStyle(
                                fontSize: 12,
                                color: Color(0xFF9CA3AF),
                              ),
                            ),
                          ],
                        ),
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }

  // ============================================================
  // TAB 3: PROFIL
  // ============================================================
  Widget _buildProfilTab() {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 22),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const SizedBox(height: 16),
          const Text(
            "Profil",
            style: TextStyle(
              fontSize: 26,
              fontWeight: FontWeight.w800,
              color: Color(0xFF111827),
            ),
          ),
          const SizedBox(height: 18),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(20),
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(18),
              border: Border.all(color: const Color(0xFFE5E7EB)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    CircleAvatar(
                      radius: 26,
                      backgroundColor: const Color(
                        0xFF1D61E7,
                      ).withValues(alpha: 0.12),
                      child: const Icon(
                        Icons.face_retouching_natural_rounded,
                        color: Color(0xFF1D61E7),
                        size: 28,
                      ),
                    ),
                    const SizedBox(width: 14),
                    const Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            "Face Anti-Spoofing",
                            style: TextStyle(
                              fontSize: 16,
                              fontWeight: FontWeight.w700,
                              color: Color(0xFF111827),
                            ),
                          ),
                          SizedBox(height: 2),
                          Text(
                            "TA-TI-Kel 4 · Institut Teknologi Del",
                            style: TextStyle(
                              fontSize: 13,
                              color: Color(0xFF6B7280),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
                const Divider(height: 28),
                const Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      "Arsitektur",
                      style: TextStyle(color: Color(0xFF6B7280)),
                    ),
                    Text(
                      "Hybrid ConvNeXt + ViT + S-Adapter",
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text(
                      "Total Deteksi Sesi Ini",
                      style: TextStyle(color: Color(0xFF6B7280)),
                    ),
                    Text(
                      "${_history.length} kali",
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  // ============================================================
  // BOTTOM NAVIGATION BAR
  // ============================================================
  Widget _buildBottomNav() {
    return Container(
      decoration: BoxDecoration(
        color: Colors.white,
        boxShadow: [
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.05),
            blurRadius: 12,
            offset: const Offset(0, -2),
          ),
        ],
      ),
      child: SafeArea(
        top: false,
        child: SizedBox(
          height: 64,
          child: Row(
            children: [
              _navItem(0, Icons.home_rounded, Icons.home_outlined, "Beranda"),
              _navItem(
                1,
                Icons.camera_alt_rounded,
                Icons.camera_alt_outlined,
                "Kamera",
              ),
              _navItem(
                2,
                Icons.history_rounded,
                Icons.history_rounded,
                "Riwayat",
              ),
              _navItem(
                3,
                Icons.person_rounded,
                Icons.person_outline_rounded,
                "Profil",
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _navItem(int idx, IconData activeIcon, IconData icon, String label) {
    final bool active = _currentTab == idx;
    const activeColor = Color(0xFF1D61E7);
    const inactiveColor = Color(0xFF6B7280);

    return Expanded(
      child: InkWell(
        onTap: () => _onTabSelected(idx),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Container(
              width: 44,
              height: 3,
              decoration: BoxDecoration(
                color: active ? activeColor : Colors.transparent,
                borderRadius: BorderRadius.circular(2),
              ),
            ),
            Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  active ? activeIcon : icon,
                  color: active ? activeColor : inactiveColor,
                  size: 24,
                ),
                const SizedBox(height: 3),
                Text(
                  label,
                  style: TextStyle(
                    fontSize: 11.5,
                    fontWeight: active ? FontWeight.w600 : FontWeight.w500,
                    color: active ? activeColor : inactiveColor,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
          ],
        ),
      ),
    );
  }
}

// ============================================================
// KOTAK DETEKSI WAJAH (BOUNDING BOX) MENGIKUTI MUKA
// ============================================================
class _FaceBoxPainter extends CustomPainter {
  final List<double> box; // [x1, y1, x2, y2]
  final Size imageSize;
  final Color color;
  final String label;
  final bool mirrorX;

  _FaceBoxPainter({
    required this.box,
    required this.imageSize,
    required this.color,
    required this.label,
    required this.mirrorX,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (imageSize.width <= 0 || imageSize.height <= 0) return;

    final scale = math.max(
      size.width / imageSize.width,
      size.height / imageSize.height,
    );
    final dx = (size.width - imageSize.width * scale) / 2.0;
    final dy = (size.height - imageSize.height * scale) / 2.0;

    double x1 = box[0] * scale + dx;
    double y1 = box[1] * scale + dy;
    double x2 = box[2] * scale + dx;
    double y2 = box[3] * scale + dy;

    if (mirrorX) {
      final mx1 = size.width - x2;
      final mx2 = size.width - x1;
      x1 = mx1;
      x2 = mx2;
    }

    final rect = Rect.fromLTRB(
      x1.clamp(4.0, size.width - 4.0),
      y1.clamp(4.0, size.height - 4.0),
      x2.clamp(4.0, size.width - 4.0),
      y2.clamp(4.0, size.height - 4.0),
    );

    final boxPaint = Paint()
      ..color = color
      ..strokeWidth = 3.2
      ..style = PaintingStyle.stroke;

    canvas.drawRRect(
      RRect.fromRectAndRadius(rect, const Radius.circular(14)),
      boxPaint,
    );

    final tp = TextPainter(
      text: TextSpan(
        text: " $label ",
        style: const TextStyle(
          color: Colors.white,
          fontSize: 12,
          fontWeight: FontWeight.w700,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();

    final labelTop = (rect.top - tp.height - 8).clamp(6.0, size.height - 28.0);
    final bgRect = RRect.fromRectAndRadius(
      Rect.fromLTWH(rect.left, labelTop, tp.width + 8, tp.height + 4),
      const Radius.circular(6),
    );
    canvas.drawRRect(bgRect, Paint()..color = color);
    tp.paint(canvas, Offset(rect.left + 4, labelTop + 2));
  }

  @override
  bool shouldRepaint(covariant _FaceBoxPainter oldDelegate) =>
      oldDelegate.box != box ||
      oldDelegate.color != color ||
      oldDelegate.label != label;
}

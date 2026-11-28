import 'dart:convert';
import 'dart:typed_data';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;

import 'tflite_service.dart';

final tfliteService = TFLiteService();

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  // Load TFLite model on Android, but skip on Windows
  if (defaultTargetPlatform != TargetPlatform.windows) {
    await tfliteService.loadModel();
  }

  runApp(const NeuroScanAI());
}

// ============================================================
// MAIN APP
// ============================================================

class NeuroScanAI extends StatelessWidget {
  const NeuroScanAI({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'NeuroScan AI',

      theme: ThemeData(
        useMaterial3: true,
        fontFamily: 'Arial',

        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF2563EB),
          brightness: Brightness.light,
        ),
      ),

      home: const HomeScreen(),
    );
  }
}

// ============================================================
// HOME SCREEN
// ============================================================

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

// ============================================================
// HOME SCREEN STATE
// ============================================================

class _HomeScreenState extends State<HomeScreen> {
  // ----------------------------------------------------------
  // FASTAPI URL
  // ----------------------------------------------------------

  // Classification API
  static const String apiUrl = 'http://127.0.0.1:8000/predict';

  // MRI Progression API
  static const String progressionApiUrl =
      'http://127.0.0.1:8000/progression/mri';

  // ----------------------------------------------------------
  // SELECTED IMAGE
  // ----------------------------------------------------------

  Uint8List? selectedImageBytes;

  String? selectedFileName;

  // ----------------------------------------------------------
  // LOADING STATES
  // ----------------------------------------------------------

  bool isSelectingImage = false;

  bool isAnalyzing = false;

  // ==========================================================
  // PICK MRI IMAGE
  // ==========================================================

  Future<void> pickMRIImage() async {
    setState(() {
      isSelectingImage = true;
    });

    try {
      final result = await FilePicker.pickFiles(
        type: FileType.custom,

        allowedExtensions: ['jpg', 'jpeg', 'png'],

        withData: true,
      );

      // ------------------------------------------------------
      // USER CANCELLED
      // ------------------------------------------------------

      if (result == null) {
        setState(() {
          isSelectingImage = false;
        });

        return;
      }

      final file = result.files.single;

      // ------------------------------------------------------
      // CHECK FILE DATA
      // ------------------------------------------------------

      if (file.bytes == null) {
        if (!mounted) return;

        setState(() {
          isSelectingImage = false;
        });

        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Unable to read the selected image.')),
        );

        return;
      }

      // ------------------------------------------------------
      // SAVE IMAGE
      // ------------------------------------------------------

      setState(() {
        selectedImageBytes = file.bytes;

        selectedFileName = file.name;

        isSelectingImage = false;
      });
    } catch (e) {
      setState(() {
        isSelectingImage = false;
      });

      if (!mounted) return;

      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text('Image selection failed: $e')));
    }
  }

  // ==========================================================
  // REMOVE IMAGE
  // ==========================================================

  void removeImage() {
    setState(() {
      selectedImageBytes = null;

      selectedFileName = null;
    });
  }

  // ==========================================================
  // ANALYZE MRI
  // ==========================================================

  Future<void> analyzeMRI() async {
    if (selectedImageBytes == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Please select an MRI image first.')),
      );
      return;
    }

    setState(() {
      isAnalyzing = true;
    });

    try {
      final bytes = selectedImageBytes!;

      if (bytes == null) {
        throw Exception('Could not read the selected image.');
      }

      // Decode image
      final originalImage = img.decodeImage(bytes);

      if (originalImage == null) {
        throw Exception('Could not decode the selected image.');
      }

      // Resize to model input size: 224 x 224
      final resizedImage = img.copyResize(
        originalImage,
        width: 224,
        height: 224,
        interpolation: img.Interpolation.linear,
      );

      // Create Float32 input
      final input = Float32List(224 * 224 * 3);

      int index = 0;

      for (int y = 0; y < 224; y++) {
        for (int x = 0; x < 224; x++) {
          final pixel = resizedImage.getPixel(x, y);

          input[index++] = pixel.r.toDouble();
          input[index++] = pixel.g.toDouble();
          input[index++] = pixel.b.toDouble();
        }
      }

      // Run TFLite prediction
      final probabilities = await tfliteService.predict(input);

      // Find highest probability class
      int predictedIndex = 0;

      for (int i = 1; i < probabilities.length; i++) {
        if (probabilities[i] > probabilities[predictedIndex]) {
          predictedIndex = i;
        }
      }

      final predictedClass = tfliteService.classNames[predictedIndex];

      final confidence = probabilities[predictedIndex] * 100;

      final probabilityMap = {
        'glioma': double.parse((probabilities[0] * 100).toStringAsFixed(2)),
        'meningioma': double.parse((probabilities[1] * 100).toStringAsFixed(2)),
        'notumor': double.parse((probabilities[2] * 100).toStringAsFixed(2)),
        'pituitary': double.parse((probabilities[3] * 100).toStringAsFixed(2)),
      };

      // Move to result screen
      if (!mounted) return;

      Navigator.push(
        context,
        MaterialPageRoute(
          builder:
              (context) => ResultScreen(
                imageBytes: selectedImageBytes!,
                fileName: selectedFileName ?? 'MRI Image',
                result: {
                  'predicted_class': predictedClass,
                  'confidence': double.parse(confidence.toStringAsFixed(2)),
                  'probabilities': probabilityMap,
                  'clinical_message':
                      'The model classified the MRI as $predictedClass. '
                      'Clinical and radiological review is required to '
                      'confirm the finding and determine the appropriate next steps.',
                  'disclaimer':
                      'This AI output is for decision-support purposes only '
                      'and must not be used as a standalone diagnosis.',
                },
              ),
        ),
      );
    } catch (e) {
      if (!mounted) return;

      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text('Prediction failed: $e')));

      print('Prediction error: $e');
    } finally {
      if (mounted) {
        setState(() {
          isAnalyzing = false;
        });
      }
    }
  }

  // ==========================================================
  // BUILD HOME SCREEN
  // ==========================================================

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFFF9F7FC),

      // ============================================================
      // APP BAR
      // ============================================================
      appBar: AppBar(
        elevation: 0,
        backgroundColor: const Color(0xFFF9F7FC),
        surfaceTintColor: Colors.transparent,
        automaticallyImplyLeading: false,

        titleSpacing: 20,

        title: Row(
          children: [
            Container(
              width: 44,
              height: 44,
              decoration: BoxDecoration(
                gradient: const LinearGradient(
                  colors: [Color(0xFF7C3AED), Color(0xFFA855F7)],
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                ),
                borderRadius: BorderRadius.circular(14),
              ),
              child: const Icon(
                Icons.psychology_rounded,
                color: Colors.white,
                size: 26,
              ),
            ),

            const SizedBox(width: 12),

            const Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'NeuroScan AI',
                  style: TextStyle(
                    fontSize: 19,
                    fontWeight: FontWeight.w800,
                    color: Color(0xFF211B35),
                  ),
                ),

                SizedBox(height: 2),

                Text(
                  'Clinical Decision Support',
                  style: TextStyle(
                    fontSize: 10.5,
                    fontWeight: FontWeight.w500,
                    color: Color(0xFF9993A8),
                  ),
                ),
              ],
            ),
          ],
        ),

        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 18),
            child: Container(
              width: 42,
              height: 42,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(14),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(0.04),
                    blurRadius: 12,
                    offset: const Offset(0, 4),
                  ),
                ],
              ),
              child: IconButton(
                onPressed: () {},
                icon: const Icon(
                  Icons.notifications_none_rounded,
                  color: Color(0xFF625D70),
                  size: 22,
                ),
              ),
            ),
          ),
        ],
      ),

      // ============================================================
      // BODY
      // ============================================================
      body: SafeArea(
        child: SingleChildScrollView(
          physics: const BouncingScrollPhysics(),

          padding: const EdgeInsets.fromLTRB(20, 12, 20, 30),

          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              // ======================================================
              // WELCOME
              // ======================================================

              const Text(
                'Welcome to NeuroScan 👋',
                style: TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.w800,
                  color: Color(0xFF211B35),
                ),
              ),

              const SizedBox(height: 6),

              const Text(
                'Analyze brain MRI scans with AI-powered tools.',
                style: TextStyle(
                  fontSize: 13,
                  color: Color(0xFF9690A3),
                  height: 1.4,
                ),
              ),

              const SizedBox(height: 20),

              // ======================================================
              // HERO CARD
              // ======================================================
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(22),

                decoration: BoxDecoration(
                  gradient: const LinearGradient(
                    colors: [
                      Color.fromARGB(255, 16, 13, 116),
                      Color.fromARGB(255, 16, 13, 116),
                      Color.fromARGB(255, 16, 13, 116),
                    ],
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                  ),

                  borderRadius: BorderRadius.circular(28),

                  boxShadow: [
                    BoxShadow(
                      color: const Color(0xFF7C3AED).withOpacity(0.22),
                      blurRadius: 24,
                      offset: const Offset(0, 10),
                    ),
                  ],
                ),

                child: Stack(
                  children: [
                    // Decorative circle
                    Positioned(
                      right: -35,
                      top: -35,
                      child: Container(
                        width: 130,
                        height: 130,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: Colors.white.withOpacity(0.08),
                        ),
                      ),
                    ),

                    Positioned(
                      right: 45,
                      bottom: -55,
                      child: Container(
                        width: 100,
                        height: 100,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: Colors.white.withOpacity(0.06),
                        ),
                      ),
                    ),

                    Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        // Small label
                        Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 11,
                            vertical: 6,
                          ),

                          decoration: BoxDecoration(
                            color: Colors.white.withOpacity(0.15),
                            borderRadius: BorderRadius.circular(20),
                          ),

                          child: const Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(
                                Icons.auto_awesome_rounded,
                                color: Colors.white,
                                size: 14,
                              ),

                              SizedBox(width: 6),

                              Text(
                                'AI POWERED',
                                style: TextStyle(
                                  color: Colors.white,
                                  fontSize: 9.5,
                                  fontWeight: FontWeight.w800,
                                  letterSpacing: 0.7,
                                ),
                              ),
                            ],
                          ),
                        ),

                        const SizedBox(height: 18),

                        const Text(
                          'Brain MRI\nAnalysis',
                          style: TextStyle(
                            color: Colors.white,
                            fontSize: 29,
                            height: 1.08,
                            fontWeight: FontWeight.w800,
                          ),
                        ),

                        const SizedBox(height: 10),

                        const Text(
                          'Detect, analyze and monitor brain tumors\nusing deep learning technology.',
                          style: TextStyle(
                            color: Colors.white70,
                            fontSize: 12.5,
                            height: 1.5,
                          ),
                        ),

                        const SizedBox(height: 20),

                        // Upload button
                        SizedBox(
                          height: 46,

                          child: ElevatedButton.icon(
                            onPressed: isSelectingImage ? null : pickMRIImage,

                            icon: const Icon(
                              Icons.upload_file_rounded,
                              size: 19,
                            ),

                            label: const Text(
                              'Upload MRI Scan',
                              style: TextStyle(
                                fontSize: 13.5,
                                fontWeight: FontWeight.w700,
                              ),
                            ),

                            style: ElevatedButton.styleFrom(
                              backgroundColor: Colors.white,
                              foregroundColor: const Color(0xFF6D28D9),
                              elevation: 0,

                              padding: const EdgeInsets.symmetric(
                                horizontal: 18,
                              ),

                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(15),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),

              const SizedBox(height: 26),
              // ======================================================
              // MRI UPLOAD / PREVIEW
              // ======================================================

              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(24),
                  border: Border.all(color: const Color(0xFFEDE8F5)),
                ),
                child:
                    selectedImageBytes == null
                        ? _buildUploadSection()
                        : _buildPreviewSection(),
              ),

              const SizedBox(
                height: 28,
              ), // ======================================================
              // MRI UPLOAD / PREVIEW
              // ======================================================

              // ======================================================
              // SECTION TITLE
              // ======================================================
              const Text(
                'Analysis Tools',
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.w800,
                  color: Color(0xFF211B35),
                ),
              ),

              const SizedBox(height: 5),

              const Text(
                'Choose a tool to continue your analysis.',
                style: TextStyle(fontSize: 12.5, color: Color(0xFF9690A3)),
              ),

              const SizedBox(height: 16),

              // ======================================================
              // AI DETECTION
              // ======================================================
              _buildDashboardToolCard(
                icon: Icons.document_scanner_rounded,
                iconColor: const Color(0xFF7C3AED),
                iconBackground: const Color(0xFFF0EAFE),

                title: 'MRI Classification',

                subtitle: 'Detect brain tumor type using deep learning.',

                tag: 'AI Detection',

                onTap: pickMRIImage,
              ),

              const SizedBox(height: 13),

              // ======================================================
              // PROGRESSION
              // ======================================================
              _buildDashboardToolCard(
                icon: Icons.timeline_rounded,
                iconColor: const Color(0xFFEA580C),
                iconBackground: const Color(0xFFFFF0E7),

                title: 'Tumor Progression',

                subtitle: 'Compare baseline and follow-up MRI scans.',

                tag: 'Progression',

                onTap: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (context) => const ProgressionScreen(),
                    ),
                  );
                },
              ),

              const SizedBox(height: 13),

              // ======================================================
              // DECISION SUPPORT
              // ======================================================
              _buildDashboardToolCard(
                icon: Icons.medical_information_rounded,
                iconColor: const Color(0xFF0891B2),
                iconBackground: const Color(0xFFE5F8FB),

                title: 'Clinical Decision Support',

                subtitle: 'Review AI findings and clinical recommendations.',

                tag: 'Support',

                onTap: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (context) => const DecisionSupportScreen(),
                    ),
                  );
                },
              ),

              const SizedBox(height: 24),

              // ======================================================
              // QUICK INFORMATION
              // ======================================================
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(17),

                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(21),

                  border: Border.all(color: const Color(0xFFEDE8F5)),

                  boxShadow: [
                    BoxShadow(
                      color: Colors.black.withOpacity(0.035),
                      blurRadius: 14,
                      offset: const Offset(0, 5),
                    ),
                  ],
                ),

                child: Row(
                  children: [
                    Container(
                      width: 48,
                      height: 48,

                      decoration: BoxDecoration(
                        color: const Color(0xFFF3EEFF),
                        borderRadius: BorderRadius.circular(15),
                      ),

                      child: const Icon(
                        Icons.verified_user_rounded,
                        color: Color(0xFF7C3AED),
                        size: 24,
                      ),
                    ),

                    const SizedBox(width: 13),

                    const Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,

                        children: [
                          Text(
                            'AI-assisted workflow',
                            style: TextStyle(
                              fontSize: 13.5,
                              fontWeight: FontWeight.w800,
                              color: Color(0xFF29233B),
                            ),
                          ),

                          SizedBox(height: 4),

                          Text(
                            'Use AI results together with professional clinical assessment.',
                            style: TextStyle(
                              fontSize: 11,
                              height: 1.45,
                              color: Color(0xFF9690A3),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),

              const SizedBox(height: 15),

              // ======================================================
              // DISCLAIMER
              // ======================================================
              _buildDisclaimer(),

              const SizedBox(height: 18),

              const Center(
                child: Text(
                  'NeuroScan AI • Brain MRI Clinical Decision Support',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Color(0xFFA29CAB), fontSize: 10.5),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildDashboardToolCard({
    required IconData icon,
    required Color iconColor,
    required Color iconBackground,
    required String title,
    required String subtitle,
    required String tag,
    required VoidCallback onTap,
  }) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(21),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(21),
          border: Border.all(color: const Color(0xFFEDE8F5)),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withOpacity(0.035),
              blurRadius: 14,
              offset: const Offset(0, 5),
            ),
          ],
        ),
        child: Row(
          children: [
            Container(
              width: 52,
              height: 52,
              decoration: BoxDecoration(
                color: iconBackground,
                borderRadius: BorderRadius.circular(16),
              ),
              child: Icon(icon, color: iconColor, size: 26),
            ),

            const SizedBox(width: 14),

            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          title,
                          style: const TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.w700,
                            color: Color(0xFF252238),
                          ),
                        ),
                      ),

                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 4,
                        ),
                        decoration: BoxDecoration(
                          color: iconBackground,
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Text(
                          tag,
                          style: TextStyle(
                            fontSize: 10,
                            fontWeight: FontWeight.w700,
                            color: iconColor,
                          ),
                        ),
                      ),
                    ],
                  ),

                  const SizedBox(height: 5),

                  Text(
                    subtitle,
                    style: const TextStyle(
                      fontSize: 12,
                      color: Color(0xFF777284),
                      height: 1.4,
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(width: 8),

            Container(
              width: 31,
              height: 31,
              decoration: BoxDecoration(
                color: const Color(0xFFF3EFFA),
                borderRadius: BorderRadius.circular(10),
              ),
              child: const Icon(
                Icons.arrow_forward_ios_rounded,
                size: 14,
                color: Color(0xFF7564A8),
              ),
            ),
          ],
        ),
      ),
    );
  }

  // ==========================================================
  // UPLOAD SECTION
  // ==========================================================

  Widget _buildUploadSection() {
    return Column(
      children: [
        const Icon(
          Icons.cloud_upload_outlined,

          size: 60,

          color: Color(0xFF2563EB),
        ),

        const SizedBox(height: 18),

        const Text(
          'Upload MRI Scan',

          style: TextStyle(
            fontSize: 22,

            fontWeight: FontWeight.bold,

            color: Color(0xFF0F172A),
          ),
        ),

        const SizedBox(height: 8),

        const Text(
          'Select a brain MRI image for analysis',

          textAlign: TextAlign.center,

          style: TextStyle(color: Color(0xFF64748B), fontSize: 15),
        ),

        const SizedBox(height: 24),

        SizedBox(
          width: double.infinity,

          height: 54,

          child: ElevatedButton.icon(
            onPressed: isSelectingImage ? null : pickMRIImage,

            icon:
                isSelectingImage
                    ? const SizedBox(
                      width: 20,
                      height: 20,

                      child: CircularProgressIndicator(
                        strokeWidth: 2,

                        color: Colors.white,
                      ),
                    )
                    : const Icon(Icons.upload_file_rounded),

            label: Text(
              isSelectingImage ? 'Selecting Image...' : 'Choose MRI Image',

              style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
            ),

            style: ElevatedButton.styleFrom(
              backgroundColor: const Color(0xFF2563EB),

              foregroundColor: Colors.white,

              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
              ),
            ),
          ),
        ),
      ],
    );
  }

  // ==========================================================
  // PREVIEW SECTION
  // ==========================================================

  Widget _buildPreviewSection() {
    return Column(
      children: [
        const Text(
          'MRI Image Selected',

          style: TextStyle(
            fontSize: 22,

            fontWeight: FontWeight.bold,

            color: Color(0xFF0F172A),
          ),
        ),

        const SizedBox(height: 18),

        Container(
          constraints: const BoxConstraints(maxHeight: 420),

          width: double.infinity,

          decoration: BoxDecoration(
            color: const Color(0xFFF1F5F9),

            borderRadius: BorderRadius.circular(18),

            border: Border.all(color: const Color(0xFFE2E8F0)),
          ),

          child: ClipRRect(
            borderRadius: BorderRadius.circular(18),

            child: Image.memory(selectedImageBytes!, fit: BoxFit.contain),
          ),
        ),

        const SizedBox(height: 16),

        Row(
          children: [
            const Icon(Icons.image_rounded, size: 20, color: Color(0xFF2563EB)),

            const SizedBox(width: 8),

            Expanded(
              child: Text(
                selectedFileName ?? 'Selected MRI',

                style: const TextStyle(
                  fontSize: 14,

                  fontWeight: FontWeight.w600,

                  color: Color(0xFF334155),
                ),

                overflow: TextOverflow.ellipsis,
              ),
            ),
          ],
        ),

        const SizedBox(height: 20),

        Row(
          children: [
            // --------------------------------------------------
            // REMOVE
            // --------------------------------------------------
            Expanded(
              child: OutlinedButton.icon(
                onPressed: isAnalyzing ? null : removeImage,

                icon: const Icon(Icons.delete_outline),

                label: const Text('Remove'),

                style: OutlinedButton.styleFrom(
                  foregroundColor: const Color(0xFFDC2626),

                  side: const BorderSide(color: Color(0xFFFCA5A5)),

                  minimumSize: const Size(0, 52),

                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
              ),
            ),

            const SizedBox(width: 12),

            // --------------------------------------------------
            // ANALYZE
            // --------------------------------------------------
            Expanded(
              child: ElevatedButton.icon(
                onPressed: isAnalyzing ? null : analyzeMRI,

                icon:
                    isAnalyzing
                        ? const SizedBox(
                          width: 20,
                          height: 20,

                          child: CircularProgressIndicator(
                            strokeWidth: 2,

                            color: Colors.white,
                          ),
                        )
                        : const Icon(Icons.analytics_rounded),

                label: Text(isAnalyzing ? 'Analyzing...' : 'Analyze MRI'),

                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF2563EB),

                  foregroundColor: Colors.white,

                  minimumSize: const Size(0, 52),

                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
              ),
            ),
          ],
        ),
      ],
    );
  }

  // ==========================================================
  // DISCLAIMER
  // ==========================================================

  Widget _buildDisclaimer() {
    return Container(
      width: double.infinity,

      padding: const EdgeInsets.all(18),

      decoration: BoxDecoration(
        color: const Color(0xFFFFFBEB),

        borderRadius: BorderRadius.circular(16),

        border: Border.all(color: const Color(0xFFFDE68A)),
      ),

      child: const Row(
        crossAxisAlignment: CrossAxisAlignment.start,

        children: [
          Icon(Icons.info_outline_rounded, color: Color(0xFFD97706)),

          SizedBox(width: 12),

          Expanded(
            child: Text(
              'This AI output is for decision-support '
              'purposes only and must not be used as a '
              'standalone diagnosis. Clinical and '
              'radiological review is required.',

              style: TextStyle(
                color: Color(0xFF92400E),

                fontSize: 13,

                height: 1.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// RESULT SCREEN
// ============================================================

class ResultScreen extends StatelessWidget {
  final Uint8List imageBytes;

  final String fileName;

  final Map<String, dynamic> result;

  const ResultScreen({
    super.key,
    required this.imageBytes,
    required this.fileName,
    required this.result,
  });

  @override
  Widget build(BuildContext context) {
    final String predictedClass =
        result['predicted_class']?.toString() ?? 'Unknown';

    final double confidence = (result['confidence'] as num?)?.toDouble() ?? 0.0;

    final Map<String, dynamic> probabilities = Map<String, dynamic>.from(
      result['probabilities'] ?? {},
    );

    final String clinicalMessage =
        result['clinical_message']?.toString() ??
        'Clinical review is required.';

    final String disclaimer =
        result['disclaimer']?.toString() ??
        'This AI output is for decision-support purposes only.';

    return Scaffold(
      backgroundColor: const Color(0xFFF8FAFC),

      // ======================================================
      // APP BAR
      // ======================================================
      appBar: AppBar(
        backgroundColor: Colors.white,

        surfaceTintColor: Colors.white,

        elevation: 0,

        title: const Text(
          'MRI Analysis Result',

          style: TextStyle(
            fontWeight: FontWeight.bold,

            color: Color(0xFF0F172A),
          ),
        ),
      ),

      // ======================================================
      // BODY
      // ======================================================
      body: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),

          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 850),

            child: Column(
              children: [
                // ==================================================
                // IMAGE
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(20),

                  decoration: BoxDecoration(
                    color: Colors.white,

                    borderRadius: BorderRadius.circular(24),

                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),

                  child: Column(
                    children: [
                      const Text(
                        'Analyzed MRI',

                        style: TextStyle(
                          fontSize: 20,

                          fontWeight: FontWeight.bold,

                          color: Color(0xFF0F172A),
                        ),
                      ),

                      const SizedBox(height: 16),

                      Container(
                        constraints: const BoxConstraints(maxHeight: 350),

                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(16),

                          child: Image.memory(imageBytes, fit: BoxFit.contain),
                        ),
                      ),

                      const SizedBox(height: 12),

                      Text(
                        fileName,

                        style: const TextStyle(
                          color: Color(0xFF64748B),

                          fontSize: 13,
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 20),

                // ==================================================
                // PREDICTION CARD
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(28),

                  decoration: BoxDecoration(
                    color: Colors.white,

                    borderRadius: BorderRadius.circular(24),

                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),

                  child: Column(
                    children: [
                      const Text(
                        'AI Prediction',

                        style: TextStyle(
                          fontSize: 18,

                          color: Color(0xFF64748B),
                        ),
                      ),

                      const SizedBox(height: 10),

                      Text(
                        _formatClassName(predictedClass),

                        textAlign: TextAlign.center,

                        style: const TextStyle(
                          fontSize: 32,

                          fontWeight: FontWeight.bold,

                          color: Color(0xFF2563EB),
                        ),
                      ),

                      const SizedBox(height: 20),

                      // ------------------------------------------------
                      // CONFIDENCE
                      // ------------------------------------------------
                      Container(
                        padding: const EdgeInsets.all(18),

                        decoration: BoxDecoration(
                          color: const Color(0xFFEFF6FF),

                          borderRadius: BorderRadius.circular(16),
                        ),

                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,

                          children: [
                            const Text(
                              'Confidence',

                              style: TextStyle(
                                fontSize: 16,

                                fontWeight: FontWeight.w600,

                                color: Color(0xFF334155),
                              ),
                            ),

                            Text(
                              '${confidence.toStringAsFixed(2)}%',

                              style: const TextStyle(
                                fontSize: 20,

                                fontWeight: FontWeight.bold,

                                color: Color(0xFF2563EB),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 20),

                // ==================================================
                // PROBABILITIES
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(24),

                  decoration: BoxDecoration(
                    color: Colors.white,

                    borderRadius: BorderRadius.circular(24),

                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),

                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      const Text(
                        'Class Probabilities',

                        style: TextStyle(
                          fontSize: 19,

                          fontWeight: FontWeight.bold,

                          color: Color(0xFF0F172A),
                        ),
                      ),

                      const SizedBox(height: 18),

                      ...probabilities.entries.map((entry) {
                        final double value = (entry.value as num).toDouble();

                        return _ProbabilityRow(
                          className: _formatClassName(entry.key),

                          value: value,
                        );
                      }),
                    ],
                  ),
                ),

                const SizedBox(height: 20),
                // ==================================================

                // ==================================================
                // CLINICAL MESSAGE
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(22),

                  decoration: BoxDecoration(
                    color: const Color(0xFFF0FDF4),

                    borderRadius: BorderRadius.circular(20),

                    border: Border.all(color: const Color(0xFFBBF7D0)),
                  ),

                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      const Icon(
                        Icons.medical_information_outlined,

                        color: Color(0xFF16A34A),
                      ),

                      const SizedBox(width: 12),

                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,

                          children: [
                            const Text(
                              'Clinical Decision Support',

                              style: TextStyle(
                                fontSize: 17,

                                fontWeight: FontWeight.bold,

                                color: Color(0xFF166534),
                              ),
                            ),

                            const SizedBox(height: 8),

                            Text(
                              clinicalMessage,

                              style: const TextStyle(
                                color: Color(0xFF166534),

                                height: 1.5,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 18),

                // ==================================================
                // DISCLAIMER
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(18),

                  decoration: BoxDecoration(
                    color: const Color(0xFFFFFBEB),

                    borderRadius: BorderRadius.circular(16),

                    border: Border.all(color: const Color(0xFFFDE68A)),
                  ),

                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      const Icon(
                        Icons.warning_amber_rounded,

                        color: Color(0xFFD97706),
                      ),

                      const SizedBox(width: 12),

                      Expanded(
                        child: Text(
                          disclaimer,

                          style: const TextStyle(
                            color: Color(0xFF92400E),

                            fontSize: 13,

                            height: 1.5,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 24),

                // ==================================================
                // DECISION SUPPORT BUTTON
                // ==================================================
                SizedBox(
                  width: double.infinity,
                  height: 52,
                  child: ElevatedButton.icon(
                    onPressed: () {
                      Navigator.push(
                        context,
                        MaterialPageRoute(
                          builder:
                              (context) => DecisionSupportScreen(
                                predictedClass: predictedClass,
                                confidence: confidence,
                                clinicalMessage: clinicalMessage,
                                disclaimer: disclaimer,
                              ),
                        ),
                      );
                    },
                    icon: const Icon(Icons.medical_information_outlined),
                    label: const Text(
                      'View Clinical Decision Support',
                      style: TextStyle(
                        fontWeight: FontWeight.bold,
                        fontSize: 15,
                      ),
                    ),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF16A34A),
                      foregroundColor: Colors.white,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                  ),
                ),

                const SizedBox(height: 12),

                // ==================================================
                // BACK BUTTON
                // ==================================================
                SizedBox(
                  width: double.infinity,

                  height: 52,

                  child: ElevatedButton.icon(
                    onPressed: () {
                      Navigator.pop(context);
                    },

                    icon: const Icon(Icons.arrow_back_rounded),

                    label: const Text(
                      'Analyze Another MRI',

                      style: TextStyle(
                        fontWeight: FontWeight.bold,

                        fontSize: 15,
                      ),
                    ),

                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF2563EB),

                      foregroundColor: Colors.white,

                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  // ==========================================================
  // FORMAT CLASS NAME
  // ==========================================================

  static String _formatClassName(String className) {
    switch (className.toLowerCase()) {
      case 'glioma':
        return 'Glioma';

      case 'meningioma':
        return 'Meningioma';

      case 'notumor':
        return 'No Tumor';

      case 'pituitary':
        return 'Pituitary';

      default:
        return className;
    }
  }
}

// ============================================================
// PROBABILITY ROW
// ============================================================

class _ProbabilityRow extends StatelessWidget {
  final String className;

  final double value;

  const _ProbabilityRow({required this.className, required this.value});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 16),

      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,

        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,

            children: [
              Text(
                className,

                style: const TextStyle(
                  fontWeight: FontWeight.w600,

                  color: Color(0xFF334155),
                ),
              ),

              Text(
                '${value.toStringAsFixed(2)}%',

                style: const TextStyle(
                  fontWeight: FontWeight.bold,

                  color: Color(0xFF2563EB),
                ),
              ),
            ],
          ),

          const SizedBox(height: 7),

          ClipRRect(
            borderRadius: BorderRadius.circular(20),

            child: LinearProgressIndicator(
              value: value / 100,

              minHeight: 9,

              backgroundColor: const Color(0xFFE2E8F0),

              color: const Color(0xFF2563EB),
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// FEATURE CARD
// ============================================================

class _FeatureCard extends StatelessWidget {
  final IconData icon;

  final String title;

  final String description;

  const _FeatureCard({
    required this.icon,
    required this.title,
    required this.description,
  });

  @override
  Widget build(BuildContext context) {
    // ----------------------------------------------------------
    // PROGRESSION CARD CLICK
    // ----------------------------------------------------------

    final bool isProgression = title == 'Progression';

    final bool isDecisionSupport = title == 'Decision Support';

    return InkWell(
      onTap:
          isProgression
              ? () {
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (context) => const ProgressionScreen(),
                  ),
                );
              }
              : isDecisionSupport
              ? () {
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (context) => const DecisionSupportScreen(),
                  ),
                );
              }
              : null,

      borderRadius: BorderRadius.circular(18),

      child: Container(
        padding: const EdgeInsets.all(18),

        decoration: BoxDecoration(
          color: Colors.white,

          borderRadius: BorderRadius.circular(18),

          border: Border.all(color: const Color(0xFFE2E8F0)),
        ),

        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,

          children: [
            // --------------------------------------------------
            // ICON
            // --------------------------------------------------
            Container(
              width: 42,

              height: 42,

              decoration: BoxDecoration(
                color: const Color(0xFFEFF6FF),

                borderRadius: BorderRadius.circular(12),
              ),

              child: Icon(icon, color: const Color(0xFF2563EB), size: 23),
            ),

            const SizedBox(height: 12),

            // --------------------------------------------------
            // TITLE
            // --------------------------------------------------
            Text(
              title,

              style: const TextStyle(
                fontSize: 15,

                fontWeight: FontWeight.bold,

                color: Color(0xFF0F172A),
              ),
            ),

            const SizedBox(height: 5),

            // --------------------------------------------------
            // DESCRIPTION
            // --------------------------------------------------
            Text(
              description,

              style: const TextStyle(
                fontSize: 12,

                height: 1.4,

                color: Color(0xFF64748B),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// ============================================================
// PROGRESSION SCREEN
// ============================================================

class ProgressionScreen extends StatefulWidget {
  const ProgressionScreen({super.key});

  @override
  State<ProgressionScreen> createState() => _ProgressionScreenState();
}

class _ProgressionScreenState extends State<ProgressionScreen> {
  // ----------------------------------------------------------
  // FASTAPI MRI PROGRESSION URL
  // ----------------------------------------------------------

  static const String apiUrl = 'http://10.0.2.2:8001/progression/mri';
  // ----------------------------------------------------------
  // SELECTED MRI FILES
  // ----------------------------------------------------------

  String? baselineMRIPath;
  String? followupMRIPath;

  // ----------------------------------------------------------
  // STATE
  // ----------------------------------------------------------

  bool isAnalyzing = false;

  Map<String, dynamic>? result;

  // ==========================================================
  // PICK BASELINE MRI
  // ==========================================================

  Future<void> pickBaselineMRI() async {
    final result = await FilePicker.pickFiles(
      type: FileType.any,
      allowMultiple: false,
    );

    if (result == null || result.files.single.path == null) {
      return;
    }
    final fileName = result.files.single.name.toLowerCase();

    if (!fileName.endsWith('.nii') && !fileName.endsWith('.nii.gz')) {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          backgroundColor: Color(0xFFDC2626),
          content: Text(
            'Invalid MRI file. Please select a .nii or .nii.gz file.',
          ),
        ),
      );

      return;
    }
    setState(() {
      baselineMRIPath = result.files.single.path!;
    });
  }

  // ==========================================================
  // PICK FOLLOW-UP MRI
  // ==========================================================

  Future<void> pickFollowupMRI() async {
    final result = await FilePicker.pickFiles(
      type: FileType.any,
      allowMultiple: false,
    );

    if (result == null || result.files.single.path == null) {
      return;
    }
    final fileName = result.files.single.name.toLowerCase();

    if (!fileName.endsWith('.nii') && !fileName.endsWith('.nii.gz')) {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          backgroundColor: Color(0xFFDC2626),
          content: Text(
            'Invalid MRI file. Please select a .nii or .nii.gz file.',
          ),
        ),
      );

      return;
    }
    setState(() {
      followupMRIPath = result.files.single.path!;
    });
  }

  // ==========================================================
  // ANALYZE MRI PROGRESSION
  // ==========================================================

  Future<void> analyzeProgression() async {
    // --------------------------------------------------------
    // VALIDATE FILES
    // --------------------------------------------------------

    if (baselineMRIPath == null || followupMRIPath == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Please select both baseline and follow-up MRI files.'),
        ),
      );

      return;
    }

    // --------------------------------------------------------
    // START LOADING
    // --------------------------------------------------------

    setState(() {
      isAnalyzing = true;
      result = null;
    });

    try {
      // ------------------------------------------------------
      // CREATE MULTIPART REQUEST
      // ------------------------------------------------------

      final request = http.MultipartRequest('POST', Uri.parse(apiUrl));

      // ------------------------------------------------------
      // ADD BASELINE MRI
      // ------------------------------------------------------

      request.files.add(
        await http.MultipartFile.fromPath('baseline_file', baselineMRIPath!),
      );

      // ------------------------------------------------------
      // ADD FOLLOW-UP MRI
      // ------------------------------------------------------

      request.files.add(
        await http.MultipartFile.fromPath('followup_file', followupMRIPath!),
      );

      // ------------------------------------------------------
      // SEND REQUEST
      // ------------------------------------------------------

      // SEND REQUEST
      print('STEP 1: Sending MRI progression request...');

      final streamedResponse = await request.send();

      print('STEP 2: Server response received.');

      final response = await http.Response.fromStream(streamedResponse);

      print('MRI PROGRESSION API STATUS: ${response.statusCode}');

      print('MRI PROGRESSION API RESPONSE: ${response.body}');

      // ------------------------------------------------------
      // SUCCESS
      // ------------------------------------------------------

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);

        if (!mounted) return;

        setState(() {
          result = Map<String, dynamic>.from(data);
        });
      }
      // ------------------------------------------------------
      // API ERROR
      // ------------------------------------------------------
      else {
        String errorMessage = 'MRI progression analysis failed.';

        try {
          final errorData = jsonDecode(response.body);

          if (errorData['detail'] != null) {
            errorMessage = errorData['detail'].toString();
          }
        } catch (_) {}

        throw Exception(errorMessage);
      }
    } catch (e) {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          backgroundColor: const Color(0xFFDC2626),
          content: Text('Analysis failed: $e'),
        ),
      );

      print('MRI progression error: $e');
    } finally {
      if (mounted) {
        setState(() {
          isAnalyzing = false;
        });
      }
    }
  }

  // ==========================================================
  // BUILD
  // ==========================================================

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFFF8FAFC),

      // ======================================================
      // APP BAR
      // ======================================================
      appBar: AppBar(
        backgroundColor: Colors.white,
        surfaceTintColor: Colors.white,
        elevation: 0,

        title: const Text(
          'Progression Analysis',
          style: TextStyle(
            fontWeight: FontWeight.bold,
            color: Color(0xFF0F172A),
          ),
        ),
      ),

      // ======================================================
      // BODY
      // ======================================================
      body: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),

          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 750),

            child: Column(
              children: [
                // ==================================================
                // HEADER
                // ==================================================

                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(30),

                  decoration: BoxDecoration(
                    gradient: const LinearGradient(
                      colors: [Color(0xFF2563EB), Color(0xFF1D4ED8)],
                    ),

                    borderRadius: BorderRadius.circular(24),
                  ),

                  child: const Column(
                    children: [
                      Icon(
                        Icons.analytics_rounded,
                        color: Colors.white,
                        size: 55,
                      ),

                      SizedBox(height: 16),

                      Text(
                        'MRI Progression Analysis',
                        textAlign: TextAlign.center,

                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 27,
                          fontWeight: FontWeight.bold,
                        ),
                      ),

                      SizedBox(height: 10),

                      Text(
                        'Compare baseline and follow-up MRI scans '
                        'to assess tumor progression.',
                        textAlign: TextAlign.center,

                        style: TextStyle(
                          color: Colors.white70,
                          fontSize: 14,
                          height: 1.5,
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 24),

                // ==================================================
                // MRI INPUT CARD
                // ==================================================
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(24),

                  decoration: BoxDecoration(
                    color: Colors.white,

                    borderRadius: BorderRadius.circular(22),

                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),

                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      const Text(
                        'MRI Scan Selection',

                        style: TextStyle(
                          fontSize: 19,
                          fontWeight: FontWeight.bold,
                          color: Color(0xFF0F172A),
                        ),
                      ),

                      const SizedBox(height: 20),

                      // ==================================================
                      // BASELINE MRI
                      // ==================================================
                      SizedBox(
                        width: double.infinity,

                        child: OutlinedButton.icon(
                          onPressed: isAnalyzing ? null : pickBaselineMRI,

                          icon: const Icon(Icons.upload_file_rounded),

                          label: Text(
                            baselineMRIPath == null
                                ? 'Select Baseline MRI'
                                : 'Baseline MRI Selected',
                          ),

                          style: OutlinedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(vertical: 16),

                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(14),
                            ),
                          ),
                        ),
                      ),

                      const SizedBox(height: 10),

                      // Baseline filename
                      if (baselineMRIPath != null)
                        Text(
                          baselineMRIPath!.split(RegExp(r'[/\\]')).last,

                          style: const TextStyle(
                            fontSize: 12,
                            color: Color(0xFF64748B),
                          ),

                          overflow: TextOverflow.ellipsis,
                        ),

                      const SizedBox(height: 18),

                      // ==================================================
                      // FOLLOW-UP MRI
                      // ==================================================
                      SizedBox(
                        width: double.infinity,

                        child: OutlinedButton.icon(
                          onPressed: isAnalyzing ? null : pickFollowupMRI,

                          icon: const Icon(Icons.upload_file_rounded),

                          label: Text(
                            followupMRIPath == null
                                ? 'Select Follow-up MRI'
                                : 'Follow-up MRI Selected',
                          ),

                          style: OutlinedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(vertical: 16),

                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(14),
                            ),
                          ),
                        ),
                      ),

                      const SizedBox(height: 10),

                      // Follow-up filename
                      if (followupMRIPath != null)
                        Text(
                          followupMRIPath!.split(RegExp(r'[/\\]')).last,

                          style: const TextStyle(
                            fontSize: 12,
                            color: Color(0xFF64748B),
                          ),

                          overflow: TextOverflow.ellipsis,
                        ),

                      const SizedBox(height: 24),

                      // ==================================================
                      // ANALYZE BUTTON
                      // ==================================================
                      SizedBox(
                        width: double.infinity,
                        height: 54,

                        child: ElevatedButton.icon(
                          onPressed: isAnalyzing ? null : analyzeProgression,

                          icon:
                              isAnalyzing
                                  ? const SizedBox(
                                    width: 20,
                                    height: 20,

                                    child: CircularProgressIndicator(
                                      strokeWidth: 2,
                                      color: Colors.white,
                                    ),
                                  )
                                  : const Icon(Icons.analytics_rounded),

                          label: Text(
                            isAnalyzing
                                ? 'Analyzing MRI...'
                                : 'Analyze MRI Progression',

                            style: const TextStyle(
                              fontSize: 15,
                              fontWeight: FontWeight.bold,
                            ),
                          ),

                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF2563EB),

                            foregroundColor: Colors.white,

                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(14),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 24),

                // ==================================================
                // RESULT
                // ==================================================
                if (result != null) _buildResultCard(),

                if (result != null) const SizedBox(height: 20),

                // ==================================================
                // INFORMATION
                // ==================================================
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(18),

                  decoration: BoxDecoration(
                    color: const Color(0xFFFFFBEB),

                    borderRadius: BorderRadius.circular(16),

                    border: Border.all(color: const Color(0xFFFDE68A)),
                  ),

                  child: const Row(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      Icon(
                        Icons.info_outline_rounded,
                        color: Color(0xFFD97706),
                      ),

                      SizedBox(width: 12),

                      Expanded(
                        child: Text(
                          'Progression analysis is intended as '
                          'decision-support information and should '
                          'be interpreted together with clinical '
                          'and radiological assessment.',

                          style: TextStyle(
                            color: Color(0xFF92400E),
                            fontSize: 13,
                            height: 1.5,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  // ==========================================================
  // RESULT CARD
  // ==========================================================

  Widget _buildResultCard() {
    final double percentageChange =
        (result!['percentage_change'] as num).toDouble();

    final String status =
        result!['progression_status']?.toString() ??
        result!['status']?.toString() ??
        'Unknown';

    final double baseline =
        (result!['baseline_volume_ml'] as num?)?.toDouble() ??
        (result!['baseline'] as num?)?.toDouble() ??
        0.0;

    final double followup =
        (result!['followup_volume_ml'] as num?)?.toDouble() ??
        (result!['followup'] as num?)?.toDouble() ??
        0.0;

    final String clinicalMessage =
        result!['clinical_message']?.toString() ??
        'Clinical and radiological review is required.';

    final String disclaimer =
        result!['disclaimer']?.toString() ??
        'This AI output is for decision-support '
            'purposes only and must not be used as a '
            'standalone diagnosis.';

    Color statusColor;
    IconData statusIcon;

    if (status == 'Progressive Disease') {
      statusColor = const Color(0xFFDC2626);
      statusIcon = Icons.trending_up_rounded;
    } else if (status == 'Positive Response') {
      statusColor = const Color(0xFF16A34A);
      statusIcon = Icons.trending_down_rounded;
    } else {
      statusColor = const Color(0xFFD97706);
      statusIcon = Icons.trending_flat_rounded;
    }

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(26),

      decoration: BoxDecoration(
        color: Colors.white,

        borderRadius: BorderRadius.circular(22),

        border: Border.all(color: const Color(0xFFE2E8F0)),
      ),

      child: Column(
        children: [
          const Text(
            'Progression Result',

            style: TextStyle(
              fontSize: 19,
              fontWeight: FontWeight.bold,
              color: Color(0xFF0F172A),
            ),
          ),

          const SizedBox(height: 22),

          Text(
            '${percentageChange >= 0 ? '+' : ''}'
            '${percentageChange.toStringAsFixed(2)}%',

            style: TextStyle(
              fontSize: 38,
              fontWeight: FontWeight.bold,
              color: statusColor,
            ),
          ),

          const SizedBox(height: 16),

          Container(
            padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),

            decoration: BoxDecoration(
              color: statusColor.withOpacity(0.10),

              borderRadius: BorderRadius.circular(14),
            ),

            child: Row(
              mainAxisSize: MainAxisSize.min,

              children: [
                Icon(statusIcon, color: statusColor),

                const SizedBox(width: 8),

                Text(
                  status,

                  style: TextStyle(
                    fontWeight: FontWeight.bold,
                    color: statusColor,
                  ),
                ),
              ],
            ),
          ),

          const SizedBox(height: 24),

          Row(
            children: [
              Expanded(
                child: _MeasurementBox(
                  title: 'Baseline',
                  value: '${baseline.toStringAsFixed(2)} mL',
                ),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: _MeasurementBox(
                  title: 'Follow-up',
                  value: '${followup.toStringAsFixed(2)} mL',
                ),
              ),
            ],
          ),

          const SizedBox(height: 20),

          // ==================================================
          // CLINICAL MESSAGE
          // ==================================================
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(18),

            decoration: BoxDecoration(
              color: const Color(0xFFF0FDF4),

              borderRadius: BorderRadius.circular(16),

              border: Border.all(color: const Color(0xFFBBF7D0)),
            ),

            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,

              children: [
                const Row(
                  children: [
                    Icon(
                      Icons.medical_information_outlined,
                      color: Color(0xFF16A34A),
                    ),

                    SizedBox(width: 10),

                    Text(
                      'Clinical Decision Support',

                      style: TextStyle(
                        fontWeight: FontWeight.bold,
                        color: Color(0xFF166534),
                      ),
                    ),
                  ],
                ),

                const SizedBox(height: 12),

                Text(
                  clinicalMessage,

                  style: const TextStyle(color: Color(0xFF166534), height: 1.5),
                ),
              ],
            ),
          ),

          const SizedBox(height: 16),

          // ==================================================
          // DISCLAIMER
          // ==================================================
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(16),

            decoration: BoxDecoration(
              color: const Color(0xFFFFFBEB),

              borderRadius: BorderRadius.circular(14),

              border: Border.all(color: const Color(0xFFFDE68A)),
            ),

            child: Text(
              disclaimer,

              style: const TextStyle(
                color: Color(0xFF92400E),
                fontSize: 12,
                height: 1.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// MEASUREMENT BOX
// ============================================================

class _MeasurementBox extends StatelessWidget {
  final String title;
  final String value;

  const _MeasurementBox({required this.title, required this.value});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(16),

      decoration: BoxDecoration(
        color: const Color(0xFFF8FAFC),

        borderRadius: BorderRadius.circular(14),

        border: Border.all(color: const Color(0xFFE2E8F0)),
      ),

      child: Column(
        children: [
          Text(
            title,

            style: const TextStyle(fontSize: 13, color: Color(0xFF64748B)),
          ),

          const SizedBox(height: 6),

          Text(
            value,

            style: const TextStyle(
              fontSize: 20,
              fontWeight: FontWeight.bold,
              color: Color(0xFF0F172A),
            ),
          ),
        ],
      ),
    );
  }
}

// ==========================================================
// RESULT CARD
// ==========================================================

// ============================================================
// DECISION SUPPORT SCREEN
// ============================================================

class DecisionSupportScreen extends StatefulWidget {
  // ------------------------------------------------------------
  // ACTUAL AI RESULT
  // ------------------------------------------------------------

  final String predictedClass;

  final double confidence;

  // ------------------------------------------------------------
  // API CLINICAL MESSAGE
  // ------------------------------------------------------------

  final String? clinicalMessage;

  final String? disclaimer;
  final String? progressionStatus;
  final double? percentageChange;

  const DecisionSupportScreen({
    super.key,
    this.predictedClass = 'Glioma',
    this.confidence = 90.0,
    this.clinicalMessage,
    this.disclaimer,
    this.progressionStatus,
    this.percentageChange,
  });

  @override
  State<DecisionSupportScreen> createState() => _DecisionSupportScreenState();
}

class _DecisionSupportScreenState extends State<DecisionSupportScreen> {
  // ==========================================================
  // STATE
  // ==========================================================

  late String selectedClass;

  late double confidence;

  String clinicalMessage = '';

  String recommendation = '';

  // ==========================================================
  // INITIAL MESSAGE
  // ==========================================================

  @override
  void initState() {
    super.initState();

    selectedClass = _formatClassName(widget.predictedClass);

    confidence = widget.confidence.clamp(0.0, 100.0);

    _generateSupport();
  }

  // ==========================================================
  // FORMAT CLASS NAME
  // ==========================================================

  String _formatClassName(String className) {
    switch (className.toLowerCase()) {
      case 'glioma':
        return 'Glioma';

      case 'meningioma':
        return 'Meningioma';

      case 'notumor':
      case 'no tumor':
        return 'No Tumor';

      case 'pituitary':
        return 'Pituitary';

      default:
        return className;
    }
  }

  // ==========================================================
  // GENERATE DECISION SUPPORT
  // ==========================================================

  void _generateSupport() {
    String message;

    String nextStep = '';

    if (widget.progressionStatus != null) {
      switch (widget.progressionStatus) {
        case 'Progressive Disease':
          message =
              'The follow-up MRI shows tumor progression of '
              '${widget.percentageChange?.toStringAsFixed(2)}%. '
              'Urgent clinical and radiological reassessment is recommended.';

          nextStep =
              'Consider prompt specialist review and further clinical assessment.';
          break;

        case 'Positive Response':
          message =
              'The follow-up MRI shows a positive treatment response with a '
              '${widget.percentageChange?.abs().toStringAsFixed(2)}% reduction '
              'in estimated tumor volume.';

          nextStep =
              'Continue clinical management and follow-up according to the treatment plan.';
          break;

        default:
          message =
              'The follow-up MRI shows Stable Disease with a '
              '${widget.percentageChange?.toStringAsFixed(2)}% change '
              'in estimated tumor volume.';

          nextStep =
              'Continue clinical and radiological follow-up as appropriate.';
      }
    }
    if (widget.progressionStatus != null) {
      switch (widget.progressionStatus) {
        case 'Progressive Disease':
          message =
              'The follow-up MRI shows tumor progression of '
              '${widget.percentageChange?.toStringAsFixed(2)}%. '
              'Urgent clinical and radiological reassessment is recommended.';
          nextStep =
              'Consider prompt specialist review and further clinical assessment.';
          break;

        case 'Positive Response':
          message =
              'The follow-up MRI shows a positive treatment response with a '
              '${widget.percentageChange?.abs().toStringAsFixed(2)}% reduction '
              'in estimated tumor volume.';
          nextStep =
              'Continue clinical management and follow-up according to the treatment plan.';
          break;

        default:
          message =
              'The follow-up MRI shows Stable Disease with a '
              '${widget.percentageChange?.toStringAsFixed(2)}% change '
              'in estimated tumor volume.';
          nextStep =
              'Continue clinical and radiological follow-up as appropriate.';
      }
    } else {}

    // If FastAPI already returned a clinical message,
    // use that actual API message.
    if (widget.clinicalMessage != null &&
        widget.clinicalMessage!.trim().isNotEmpty &&
        selectedClass == _formatClassName(widget.predictedClass)) {
      message = widget.clinicalMessage!.trim();
    } else {
      switch (selectedClass) {
        case 'Glioma':
          message =
              'The model classified the MRI as Glioma. '
              'Clinical and radiological review is required '
              'to confirm the finding and determine the '
              'appropriate next steps.';

          break;

        case 'Meningioma':
          message =
              'The model classified the MRI as Meningioma. '
              'Clinical and radiological review is required '
              'to confirm the finding and determine the '
              'appropriate next steps.';

          break;

        case 'Pituitary':
          message =
              'The model classified the MRI as Pituitary '
              'tumor. Clinical and radiological review is '
              'required to confirm the finding and determine '
              'the appropriate next steps.';

          break;

        case 'No Tumor':
          message =
              'The model classified the MRI as No Tumor. '
              'Clinical interpretation should still be '
              'performed together with the complete '
              'radiological assessment.';

          break;

        default:
          message =
              'Clinical and radiological review is required '
              'to interpret the AI output.';
      }
    }
    // ----------------------------------------------------------
    // USE API MESSAGE OR CLASSIFICATION MESSAGE
    // ----------------------------------------------------------

    if (widget.progressionStatus != null) {
      // Progression result already has its own decision support.
      if (widget.clinicalMessage != null &&
          widget.clinicalMessage!.trim().isNotEmpty) {
        message = widget.clinicalMessage!.trim();
      }
    } else {
      // Classification result
      if (widget.clinicalMessage != null &&
          widget.clinicalMessage!.trim().isNotEmpty) {
        message = widget.clinicalMessage!.trim();
      } else {
        switch (selectedClass) {
          case 'Glioma':
            message =
                'The model classified the MRI as Glioma. '
                'Clinical and radiological review is required '
                'to confirm the finding and determine the '
                'appropriate next steps.';
            break;

          case 'Meningioma':
            message =
                'The model classified the MRI as Meningioma. '
                'Clinical and radiological review is required '
                'to confirm the finding and determine the '
                'appropriate next steps.';
            break;

          case 'Pituitary':
            message =
                'The model classified the MRI as Pituitary tumor. '
                'Clinical and radiological review is required '
                'to confirm the finding and determine the '
                'appropriate next steps.';
            break;

          case 'No Tumor':
            message =
                'The model classified the MRI as No Tumor. '
                'Clinical interpretation should still be '
                'performed together with the complete '
                'radiological assessment.';
            break;

          default:
            message =
                'Clinical and radiological review is required '
                'to interpret the AI output.';
        }
      }
    }
    // ----------------------------------------------------------
    // RECOMMENDED NEXT STEP
    // ----------------------------------------------------------

    if (widget.progressionStatus == null) {
      switch (selectedClass) {
        case 'Glioma':
        case 'Meningioma':
        case 'Pituitary':
          nextStep =
              'Consider specialist radiological assessment '
              'and appropriate clinical follow-up.';
          break;

        case 'No Tumor':
          nextStep =
              'Continue clinical and radiological assessment '
              'according to the patient context.';
          break;

        default:
          nextStep =
              'Review the MRI together with a qualified '
              'healthcare professional.';
      }
    }
    if (!mounted) return;

    setState(() {
      clinicalMessage = message;

      recommendation = nextStep;
    });
  }

  // ==========================================================
  // BUILD
  // ==========================================================

  @override
  Widget build(BuildContext context) {
    final bool isActualAiResult =
        widget.clinicalMessage != null &&
        widget.clinicalMessage!.trim().isNotEmpty;

    return Scaffold(
      backgroundColor: const Color(0xFFF8FAFC),

      // ======================================================
      // APP BAR
      // ======================================================
      appBar: AppBar(
        backgroundColor: Colors.white,

        surfaceTintColor: Colors.white,

        elevation: 0,

        title: const Text(
          'Decision Support',

          style: TextStyle(
            fontWeight: FontWeight.bold,

            color: Color(0xFF0F172A),
          ),
        ),
      ),

      // ======================================================
      // BODY
      // ======================================================
      body: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),

          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 750),

            child: Column(
              children: [
                // ==================================================
                // HEADER
                // ==================================================
                const SizedBox(height: 28),
                const SizedBox(height: 24),

                // ==================================================
                // AI RESULT CARD
                // ==================================================
                const SizedBox(height: 24),

                // ==================================================
                // CLINICAL MESSAGE
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(24),

                  decoration: BoxDecoration(
                    color: const Color(0xFFF0FDF4),

                    borderRadius: BorderRadius.circular(20),

                    border: Border.all(color: const Color(0xFFBBF7D0)),
                  ),

                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      Row(
                        children: [
                          Container(
                            padding: const EdgeInsets.all(9),

                            decoration: BoxDecoration(
                              color: const Color(0xFFDCFCE7),

                              borderRadius: BorderRadius.circular(10),
                            ),

                            child: const Icon(
                              Icons.local_hospital_rounded,

                              color: Color(0xFF15803D),

                              size: 21,
                            ),
                          ),

                          const SizedBox(width: 12),

                          const Text(
                            'Clinical Interpretation',

                            style: TextStyle(
                              fontSize: 17,

                              fontWeight: FontWeight.bold,

                              color: Color(0xFF166534),
                            ),
                          ),
                        ],
                      ),

                      const SizedBox(height: 16),

                      Text(
                        clinicalMessage,

                        style: const TextStyle(
                          fontSize: 14,

                          height: 1.6,

                          color: Color(0xFF166534),
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 18),

                // ==================================================
                // RECOMMENDED NEXT STEP
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(24),

                  decoration: BoxDecoration(
                    color: Colors.white,

                    borderRadius: BorderRadius.circular(20),

                    border: Border.all(color: const Color(0xFFE2E8F0)),
                  ),

                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      const Row(
                        children: [
                          Icon(
                            Icons.arrow_forward_rounded,

                            color: Color(0xFF2563EB),
                          ),

                          SizedBox(width: 10),

                          Text(
                            'Recommended Next Step',

                            style: TextStyle(
                              fontSize: 17,

                              fontWeight: FontWeight.bold,

                              color: Color(0xFF0F172A),
                            ),
                          ),
                        ],
                      ),

                      const SizedBox(height: 14),

                      Text(
                        recommendation,

                        style: const TextStyle(
                          fontSize: 14,

                          height: 1.6,

                          color: Color(0xFF475569),
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 18),

                // ==================================================
                // DISCLAIMER
                // ==================================================
                Container(
                  width: double.infinity,

                  padding: const EdgeInsets.all(18),

                  decoration: BoxDecoration(
                    color: const Color(0xFFFFFBEB),

                    borderRadius: BorderRadius.circular(16),

                    border: Border.all(color: const Color(0xFFFDE68A)),
                  ),

                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,

                    children: [
                      const Icon(
                        Icons.warning_amber_rounded,

                        color: Color(0xFFD97706),
                      ),

                      const SizedBox(width: 12),

                      Expanded(
                        child: Text(
                          widget.disclaimer != null &&
                                  widget.disclaimer!.trim().isNotEmpty
                              ? widget.disclaimer!.trim()
                              : 'This AI output is for decision-support '
                                  'purposes only and must not be used as a '
                                  'standalone diagnosis. Clinical and '
                                  'radiological review is required.',

                          style: const TextStyle(
                            fontSize: 13,

                            height: 1.5,

                            color: Color(0xFF92400E),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

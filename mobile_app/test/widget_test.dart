import 'package:flutter_test/flutter_test.dart';

import 'package:mobile_app/main.dart';

void main() {
  testWidgets('NeuroScan AI home screen loads', (WidgetTester tester) async {
    await tester.pumpWidget(const NeuroScanAI());

    expect(find.text('NeuroScan AI'), findsOneWidget);

    expect(find.text('AI-Powered Brain MRI Analysis'), findsOneWidget);

    expect(find.text('Upload MRI Scan'), findsOneWidget);

    expect(find.text('Choose MRI Image'), findsOneWidget);

    expect(find.text('AI Detection'), findsOneWidget);

    expect(find.text('Progression'), findsOneWidget);

    expect(find.text('Decision Support'), findsOneWidget);
  });
}

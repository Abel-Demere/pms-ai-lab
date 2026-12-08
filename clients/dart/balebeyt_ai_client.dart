// How BaleBeyt (Flutter/Dart) calls the pms-ai-lab API.
//
// The app already holds a Supabase session for the signed-in landlord; its access token is
// the bearer token here, and the API derives the landlord from it. Nothing in a request can
// choose another landlord, and the API never sends a message: drafts come back as text.
//
// Run against a local API (see README "AI API"):
//   dart run clients/dart/balebeyt_ai_client.dart http://localhost:8600 <token>
//
// This file uses only dart:io so it runs without a pubspec. In the Flutter app, use
// package:http (works on web too) behind BaleBeyt's existing data-source abstraction, and pass
// `Supabase.instance.client.auth.currentSession?.accessToken` as the token. Responses are capped
// (200 rows, 200 actions), so decoding them on the UI isolate is fine; move it to
// `Isolate.run` if those limits are ever raised.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

class AiApiException implements Exception {
  AiApiException(this.statusCode, this.message, {this.retryAfter});

  final int statusCode;
  final String message;
  final Duration? retryAfter;

  /// 401: sign in again. 429/503: show the message and retry after [retryAfter].
  bool get isRetryable => statusCode == 429 || statusCode == 503;

  @override
  String toString() => 'AiApiException($statusCode): $message';
}

class AskResult {
  AskResult.fromJson(Map<String, dynamic> j)
      : status = j['status'] as String,
        answer = j['answer'] as String?,
        answerSource = j['answer_source'] as String?,
        sql = j['sql'] as String?,
        columns = (j['columns'] as List).cast<String>(),
        rows = (j['rows'] as List).map((r) => (r as List).toList()).toList(),
        truncated = j['truncated'] as bool,
        error = j['error'] as String?;

  /// ok | rejected (the guard refused the query) | sql_error | timeout
  final String status;
  final String? answer;

  /// llm, or readout when the model's wording had a number that is not in the result.
  final String? answerSource;
  final String? sql;
  final List<String> columns;
  final List<List<dynamic>> rows;
  final bool truncated;
  final String? error;

  bool get isOk => status == 'ok';
}

class NextAction {
  NextAction.fromJson(Map<String, dynamic> j)
      : id = j['id'] as String,
        type = j['type'] as String,
        label = j['label'] as String,
        subject = j['subject'] as String,
        rule = j['rule'] as String,
        priority = (j['priority'] as num).toDouble(),
        impactEtb = (j['impact_etb'] as num).toDouble(),
        facts = (j['facts'] as Map).cast<String, dynamic>();

  final String id;
  final String type;
  final String label;
  final String subject;
  final String rule;
  final double priority;
  final double impactEtb;
  final Map<String, dynamic> facts;
}

class ActionExplanation {
  ActionExplanation.fromJson(Map<String, dynamic> j)
      : reason = j['reason'] as String,
        draftMessage = j['message'] as String?,
        source = j['source'] as String,
        citedFields = (j['cited_fields'] as List).cast<String>();

  final String reason;

  /// Editable text for the landlord to review and send through their own channel.
  final String? draftMessage;

  /// llm, or template when the model was offline or its text failed the grounding checks.
  final String source;
  final List<String> citedFields;
}

class BaleBeytAiClient {
  BaleBeytAiClient({
    required this.baseUrl,
    required this.accessToken,
    this.timeout = const Duration(seconds: 90),
  });

  final Uri baseUrl;
  final String Function() accessToken; // read on every call, so a refreshed session is used
  final Duration timeout;
  final HttpClient _http = HttpClient();

  Future<AskResult> ask(String question) async =>
      AskResult.fromJson(await _send('POST', '/v1/portfolio/ask', body: {'question': question}));

  Future<List<NextAction>> recommendations({List<String> types = const [], int limit = 50}) async {
    final query = <String, dynamic>{'limit': '$limit', if (types.isNotEmpty) 'type': types};
    final page = await _send('GET', '/v1/recommendations', query: query);
    return (page['items'] as List).map((i) => NextAction.fromJson(i as Map<String, dynamic>)).toList();
  }

  Future<ActionExplanation> explain(String actionId) async =>
      ActionExplanation.fromJson(await _send('POST', '/v1/recommendations/$actionId/explain'));

  void close() => _http.close(force: true);

  Future<Map<String, dynamic>> _send(String method, String path,
      {Map<String, dynamic>? body, Map<String, dynamic>? query}) async {
    final uri = baseUrl.replace(path: path, queryParameters: query);
    final request = await _http.openUrl(method, uri).timeout(timeout);
    request.headers
      ..set(HttpHeaders.authorizationHeader, 'Bearer ${accessToken()}')
      ..set(HttpHeaders.acceptHeader, 'application/json');
    if (body != null) {
      request.headers.contentType = ContentType.json;
      request.write(jsonEncode(body));
    }
    final response = await request.close().timeout(timeout);
    final text = await response.transform(utf8.decoder).join().timeout(timeout);
    final decoded = text.isEmpty ? <String, dynamic>{} : jsonDecode(text);
    if (response.statusCode >= 400) {
      final detail = decoded is Map ? decoded['detail'] : null;
      final retry = int.tryParse(response.headers.value('retry-after') ?? '');
      throw AiApiException(response.statusCode, detail is String ? detail : 'Request failed',
          retryAfter: retry == null ? null : Duration(seconds: retry));
    }
    return decoded as Map<String, dynamic>;
  }
}

Future<void> main(List<String> args) async {
  if (args.length != 2) {
    stderr.writeln('usage: dart run balebeyt_ai_client.dart <base-url> <token>');
    exitCode = 64;
    return;
  }
  final client = BaleBeytAiClient(baseUrl: Uri.parse(args[0]), accessToken: () => args[1]);
  try {
    final watch = Stopwatch()..start();
    final answer = await client.ask('How many tenants are currently overdue on rent?');
    print('ask (${watch.elapsedMilliseconds} ms): ${answer.status}/${answer.answerSource} | ${answer.answer}');
    print('  sql: ${answer.sql}');

    watch.reset();
    final actions = await client.recommendations(types: ['overdue_follow_up'], limit: 3);
    print('recommendations (${watch.elapsedMilliseconds} ms): ${actions.length} shown');
    for (final a in actions) {
      print('  ${a.priority.toStringAsFixed(2)}  ${a.label}: ${a.subject}');
    }

    if (actions.isNotEmpty) {
      watch.reset();
      final e = await client.explain(actions.first.id);
      print('explain (${watch.elapsedMilliseconds} ms, ${e.source}): ${e.reason}');
      print('  draft (not sent): ${e.draftMessage}');
    }
  } on AiApiException catch (e) {
    stderr.writeln(e);
    exitCode = 1;
  } finally {
    client.close();
  }
}

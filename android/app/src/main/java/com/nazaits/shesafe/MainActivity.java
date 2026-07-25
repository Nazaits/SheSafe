package com.nazaits.shesafe;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.os.Bundle;
import android.provider.Settings;
import android.text.TextUtils;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class MainActivity extends Activity {
    private static final int DASHBOARD_LIMIT = 80;
    private static final DateTimeFormatter TIME_FORMATTER =
            DateTimeFormatter.ofPattern("HH:mm:ss").withZone(ZoneId.systemDefault());

    private TextView catText;
    private TextView riskText;
    private TextView signalsText;
    private TextView riskDashboardText;
    private TextView historyText;
    private Button accessibilityButton;

    private MessageStore store;
    private RiskAnalyzer analyzer;
    private CatCompanion companion;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        store = new MessageStore(this);
        analyzer = new ModelRiskAnalyzer(this);
        companion = new CatCompanion();

        catText = findViewById(R.id.catText);
        riskText = findViewById(R.id.riskText);
        signalsText = findViewById(R.id.signalsText);
        riskDashboardText = findViewById(R.id.riskDashboardText);
        historyText = findViewById(R.id.historyText);

        Button refreshButton = findViewById(R.id.refreshButton);
        Button clearButton = findViewById(R.id.clearButton);
        accessibilityButton = findViewById(R.id.accessibilityButton);
        Button notificationButton = findViewById(R.id.notificationButton);

        refreshButton.setOnClickListener(view -> renderAssessment());
        clearButton.setOnClickListener(view -> clearLogs());
        accessibilityButton.setOnClickListener(view -> openSettings(Settings.ACTION_ACCESSIBILITY_SETTINGS));
        notificationButton.setOnClickListener(view -> openSettings(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS));

        // DEV harness: summon Sena to test her look + animation without Instagram. Remove for release.
        Button demoButton = findViewById(R.id.demoButton);
        demoButton.setOnClickListener(view -> toggleDemo(demoButton));
        // Lets an emulator/adb auto-start the demo:
        //   am start -n <pkg>/com.nazaits.shesafe.MainActivity --ez autodemo true
        if (getIntent() != null && getIntent().getBooleanExtra("autodemo", false)) {
            demoButton.postDelayed(demoButton::performClick, 900);
        }

        renderAssessment();
    }

    // DEV harness: toggles the accessibility service's demo mode via a same-app broadcast, so Sena
    // appears on any screen and cycles calm -> notice -> concern -> protect. Remove before release.
    private boolean demoOn = false;

    private void toggleDemo(Button demoButton) {
        demoOn = !demoOn;
        Intent intent = new Intent(SheSafeAccessibilityService.ACTION_DEV_DEMO);
        intent.setPackage(getPackageName());
        intent.putExtra("mode", demoOn ? "start" : "stop");
        sendBroadcast(intent);
        demoButton.setText(demoOn ? "STOP SENA DEMO" : "DEMO SENA (DEV)");
        if (demoOn && !isMonitoringOn()) {
            Toast.makeText(this,
                    "Enable \"SheSafe visible chat reader\" in Accessibility first, then tap Demo again.",
                    Toast.LENGTH_LONG).show();
        }
    }

    private void clearLogs() {
        store.clear();
        Toast.makeText(this, "Dashboard logs cleared.", Toast.LENGTH_SHORT).show();
        renderAssessment();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (store != null) {
            renderAssessment();
        }
    }

    private void openSettings(String action) {
        startActivity(new Intent(action));
    }

    /** True when SheSafe's accessibility service is currently enabled by the user. */
    private boolean isMonitoringOn() {
        String flat = new ComponentName(this, SheSafeAccessibilityService.class).flattenToString();
        String enabled = Settings.Secure.getString(
                getContentResolver(), Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES);
        if (TextUtils.isEmpty(enabled)) {
            return false;
        }
        for (String component : enabled.split(":")) {
            if (flat.equalsIgnoreCase(component)) {
                return true;
            }
        }
        return false;
    }

    private void renderAssessment() {
        // If Sena's service was switched off (e.g. Android/MIUI disables it when the app is
        // force-killed), the cat can't run and we can't turn it back on from code — so make it
        // unmistakable and one tap to re-enable.
        boolean monitoringOn = isMonitoringOn();
        accessibilityButton.setText(monitoringOn
                ? "Accessibility settings"
                : "!  TURN SENA BACK ON");

        List<MessageEvent> dashboardMessages = store.allMessages();
        List<MessageEvent> cleanMessages = cleanMessages(dashboardMessages);
        RiskAssessment assessment = strongestAssessment(cleanMessages);
        riskText.setText(monitoringOn
                ? String.format(Locale.US, "Risk: %s (%d/100)",
                    assessment.level.toUpperCase(Locale.US), assessment.score)
                : "Monitoring: OFF");
        if (monitoringOn) {
            catText.setText(companion.respond(assessment));
        } else {
            catText.setText("Sena is asleep - monitoring is OFF.\n"
                    + "Tap \"TURN SENA BACK ON\" below, then enable "
                    + "\"SheSafe visible chat reader\". (Turning the app off switches her "
                    + "off, and Android only lets you switch her back on yourself.)");
        }
        signalsText.setText(signalText(assessment));
        riskDashboardText.setText(riskDashboardText(cleanMessages));
        historyText.setText(historyText(cleanMessages, dashboardMessages.size()));
    }

    private List<MessageEvent> cleanMessages(List<MessageEvent> messages) {
        List<MessageEvent> clean = new java.util.ArrayList<>();
        for (MessageEvent message : messages) {
            if (MessageClassifier.isMessageLike(message.text)) {
                clean.add(message);
            }
        }
        return clean;
    }

    private RiskAssessment strongestAssessment(
            List<MessageEvent> allMessages
    ) {
        RiskAssessment strongest = analyzer.assess(new java.util.ArrayList<>());
        Map<String, List<MessageEvent>> byConversation = groupByConversation(allMessages);
        for (List<MessageEvent> conversationMessages : byConversation.values()) {
            RiskAssessment grouped = analyzer.assess(tail(conversationMessages, 50));
            if (grouped.score > strongest.score) {
                strongest = grouped;
            }
            for (MessageEvent message : tail(conversationMessages, DASHBOARD_LIMIT)) {
                RiskAssessment single = analyzer.assess(java.util.Arrays.asList(message));
                if (single.score > strongest.score) {
                    strongest = single;
                }
            }
        }
        return strongest;
    }

    private String signalText(RiskAssessment assessment) {
        if (assessment.reasons.isEmpty()) {
            return "Signals: none in the recent buffer.";
        }
        StringBuilder builder = new StringBuilder("Signals:\n");
        for (String reason : assessment.reasons) {
            builder.append("- ").append(reason).append('\n');
        }
        return builder.toString().trim();
    }

    private String riskDashboardText(List<MessageEvent> messages) {
        if (messages.isEmpty()) {
            return "Risk incidents:\nNone yet.";
        }

        StringBuilder builder = new StringBuilder("Risk incidents:\n");
        int found = 0;

        Map<String, List<MessageEvent>> grouped = groupByConversation(messages);
        for (Map.Entry<String, List<MessageEvent>> entry : grouped.entrySet()) {
            List<MessageEvent> conversationMessages = entry.getValue();
            RiskAssessment conversationRisk = analyzer.assess(tail(conversationMessages, 50));
            if (conversationRisk.score < 15) {
                continue;
            }

            MessageEvent latest = conversationMessages.get(conversationMessages.size() - 1);
            builder.append(formatTime(latest.timestamp))
                    .append(" | ")
                    .append(entry.getKey())
                    .append(" | ")
                    .append(conversationRisk.level.toUpperCase(Locale.US))
                    .append(" ")
                    .append(conversationRisk.score)
                    .append("/100")
                    .append('\n')
                    .append("Latest message: ")
                    .append(latest.text)
                    .append('\n');

            for (String reason : conversationRisk.reasons) {
                builder.append("- ").append(reason).append('\n');
            }
            builder.append("Action: ")
                    .append(conversationRisk.suggestedAction)
                    .append("\n\n");

            found++;
            if (found >= 12) {
                break;
            }
        }

        if (found == 0) {
            return "Risk incidents:\nNone found in captured messages yet.";
        }
        return builder.toString().trim();
    }

    private String historyText(List<MessageEvent> messages, int rawCount) {
        if (messages.isEmpty()) {
            return "Likely messages:\nNone yet. Raw Accessibility items captured: " + rawCount;
        }
        List<MessageEvent> newestFirst = new java.util.ArrayList<>(messages);
        Collections.reverse(newestFirst);

        StringBuilder builder = new StringBuilder("Likely messages");
        if (rawCount > messages.size()) {
            builder.append(" (filtered ")
                    .append(rawCount - messages.size())
                    .append(" UI items)");
        }
        builder.append(":\n");
        int count = Math.min(DASHBOARD_LIMIT, newestFirst.size());
        for (int index = 0; index < count; index++) {
            MessageEvent message = newestFirst.get(index);
            builder.append(formatTime(message.timestamp))
                    .append(" | ")
                    .append(message.sourceApp)
                    .append(" | ")
                    .append(message.conversation)
                    .append(" | ")
                    .append(message.text)
                    .append('\n');
        }
        return builder.toString().trim();
    }

    private Map<String, List<MessageEvent>> groupByConversation(List<MessageEvent> messages) {
        List<MessageEvent> newestFirst = new java.util.ArrayList<>(messages);
        Collections.reverse(newestFirst);
        Map<String, List<MessageEvent>> groupedNewestFirst = new LinkedHashMap<>();
        for (MessageEvent message : newestFirst) {
            String key = message.sourceApp + " / " + message.conversation;
            if (!groupedNewestFirst.containsKey(key)) {
                groupedNewestFirst.put(key, new java.util.ArrayList<>());
            }
            groupedNewestFirst.get(key).add(message);
        }

        Map<String, List<MessageEvent>> groupedChronological = new LinkedHashMap<>();
        for (Map.Entry<String, List<MessageEvent>> entry : groupedNewestFirst.entrySet()) {
            List<MessageEvent> chronological = new java.util.ArrayList<>(entry.getValue());
            Collections.reverse(chronological);
            groupedChronological.put(entry.getKey(), chronological);
        }
        return groupedChronological;
    }

    private List<MessageEvent> tail(List<MessageEvent> messages, int limit) {
        int start = Math.max(0, messages.size() - limit);
        return new java.util.ArrayList<>(messages.subList(start, messages.size()));
    }

    private String formatTime(String timestamp) {
        try {
            return TIME_FORMATTER.format(Instant.parse(timestamp));
        } catch (RuntimeException error) {
            return timestamp;
        }
    }
}

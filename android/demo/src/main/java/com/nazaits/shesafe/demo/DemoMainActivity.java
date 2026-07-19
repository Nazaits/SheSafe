package com.nazaits.shesafe.demo;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.provider.Settings;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

public class DemoMainActivity extends Activity {
    private TextView statusText;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_demo_main);

        statusText = findViewById(R.id.statusText);
        Button accessibilityButton = findViewById(R.id.accessibilityButton);
        Button instagramButton = findViewById(R.id.instagramButton);

        accessibilityButton.setOnClickListener(view ->
                startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        );

        instagramButton.setOnClickListener(view -> {
            Intent launch = getPackageManager().getLaunchIntentForPackage("com.instagram.android");
            if (launch != null) {
                statusText.setText("Opening Instagram. If the companion does not wave, MIUI killed the listener; toggle the SheSafe Demo accessibility service off and back on.");
                startActivity(launch);
            } else {
                Intent webIntent = new Intent(Intent.ACTION_VIEW, Uri.parse("https://www.instagram.com/"));
                startActivity(webIntent);
                Toast.makeText(this, "Instagram app not found; opening web.", Toast.LENGTH_SHORT).show();
            }
        });
    }

    @Override
    protected void onResume() {
        super.onResume();
        updateStatus();
    }

    private void updateStatus() {
        if (isDemoAccessibilityEnabled()) {
            statusText.setText("Accessibility is enabled. On MIUI, do not swipe away or clean SheSafe Demo from recents. If the companion stops, toggle this accessibility service off and back on.");
        } else {
            statusText.setText("Accessibility is off. Open Accessibility Settings and enable \"SheSafe Demo Instagram companion\" before opening Instagram.");
        }
    }

    private boolean isDemoAccessibilityEnabled() {
        String enabledServices = Settings.Secure.getString(
                getContentResolver(),
                Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES
        );
        if (enabledServices == null) {
            return false;
        }
        ComponentName componentName = new ComponentName(this, DemoAccessibilityService.class);
        return enabledServices.toLowerCase().contains(componentName.flattenToString().toLowerCase());
    }
}

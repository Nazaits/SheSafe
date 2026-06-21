package com.nazaits.shesafe;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

public final class MonitoredApps {
    private static final Set<String> PACKAGES = new HashSet<>(Arrays.asList(
            "com.whatsapp",
            "com.whatsapp.w4b",
            "com.instagram.android",
            "org.telegram.messenger",
            "com.viber.voip"
    ));

    private MonitoredApps() {
    }

    public static boolean isMonitored(String packageName) {
        return packageName != null && PACKAGES.contains(packageName);
    }

    public static String friendlyName(String packageName) {
        if ("com.whatsapp".equals(packageName) || "com.whatsapp.w4b".equals(packageName)) {
            return "WhatsApp";
        }
        if ("com.instagram.android".equals(packageName)) {
            return "Instagram";
        }
        if ("org.telegram.messenger".equals(packageName)) {
            return "Telegram";
        }
        if ("com.viber.voip".equals(packageName)) {
            return "Viber";
        }
        return packageName == null ? "unknown" : packageName;
    }
}

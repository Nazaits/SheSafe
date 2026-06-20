package com.nazaits.shesafe;

import android.service.notification.NotificationListenerService;
import android.service.notification.StatusBarNotification;
import android.util.Log;

public class SheSafeNotificationListenerService extends NotificationListenerService {
    private static final String TAG = "SheSafeNotify";
    @Override
    public void onNotificationPosted(StatusBarNotification notification) {
        if (notification == null || notification.getNotification() == null) {
            return;
        }

        String packageName = notification.getPackageName();
        if (!MonitoredApps.isMonitored(packageName)) {
            return;
        }
        Log.d(TAG, "Ignored notification from " + packageName
                + "; risk is evaluated only after the user opens the chat.");
    }
}

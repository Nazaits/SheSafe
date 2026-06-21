package com.nazaits.shesafe;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

public final class PublicLogExporter {
    private static final String DIRECTORY = "Download/SheSafe/";
    private static final String FILE_NAME = "messages.txt";

    private PublicLogExporter() {
    }

    public static void append(Context context, String line) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                appendWithMediaStore(context, line);
            } else {
                appendLegacy(line);
            }
        } catch (IOException ignored) {
            // Public export is best-effort. Internal storage remains the source of truth.
        }
    }

    public static void clear(Context context) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                Uri uri = findOrCreateDownloadUri(context);
                try (OutputStream stream = context.getContentResolver().openOutputStream(uri, "wt")) {
                    if (stream != null) {
                        stream.write("".getBytes(StandardCharsets.UTF_8));
                    }
                }
            } else {
                File file = legacyFile();
                File parent = file.getParentFile();
                if (parent != null) {
                    parent.mkdirs();
                }
                try (FileOutputStream stream = new FileOutputStream(file, false)) {
                    stream.write("".getBytes(StandardCharsets.UTF_8));
                }
            }
        } catch (IOException ignored) {
            // Ignore public export cleanup failures.
        }
    }

    private static void appendWithMediaStore(Context context, String line) throws IOException {
        Uri uri = findOrCreateDownloadUri(context);
        try (OutputStream stream = context.getContentResolver().openOutputStream(uri, "wa")) {
            if (stream != null) {
                stream.write((line + "\n").getBytes(StandardCharsets.UTF_8));
            }
        }
    }

    private static Uri findOrCreateDownloadUri(Context context) throws IOException {
        ContentResolver resolver = context.getContentResolver();
        Uri collection = MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY);

        String[] projection = new String[]{MediaStore.Downloads._ID};
        String selection = MediaStore.Downloads.DISPLAY_NAME + "=? AND "
                + MediaStore.Downloads.RELATIVE_PATH + "=?";
        String[] args = new String[]{FILE_NAME, DIRECTORY};

        try (Cursor cursor = resolver.query(collection, projection, selection, args, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                long id = cursor.getLong(0);
                return Uri.withAppendedPath(collection, String.valueOf(id));
            }
        }

        ContentValues values = new ContentValues();
        values.put(MediaStore.Downloads.DISPLAY_NAME, FILE_NAME);
        values.put(MediaStore.Downloads.MIME_TYPE, "text/plain");
        values.put(MediaStore.Downloads.RELATIVE_PATH, DIRECTORY);

        Uri created = resolver.insert(collection, values);
        if (created == null) {
            throw new IOException("Could not create public SheSafe log file.");
        }
        return created;
    }

    private static void appendLegacy(String line) throws IOException {
        File file = legacyFile();
        File parent = file.getParentFile();
        if (parent != null) {
            parent.mkdirs();
        }
        try (FileOutputStream stream = new FileOutputStream(file, true)) {
            stream.write((line + "\n").getBytes(StandardCharsets.UTF_8));
        }
    }

    private static File legacyFile() {
        return new File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                "SheSafe/messages.txt"
        );
    }
}

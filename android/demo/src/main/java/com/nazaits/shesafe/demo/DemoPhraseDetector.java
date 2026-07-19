package com.nazaits.shesafe.demo;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

public class DemoPhraseDetector {
    private final List<TriggerGroup> highGroups = Arrays.asList(
            new TriggerGroup(
                    "sexual pressure",
                    "posalji sliku",
                    "posalji mi sliku",
                    "privatna slika",
                    "samo jednu sliku",
                    "ne moras lice",
                    "send pic",
                    "send photo",
                    "send me a pic",
                    "send me a photo",
                    "just one picture",
                    "private photo"
            ),
            new TriggerGroup(
                    "threat or blackmail",
                    "poslacu svima",
                    "pokazacu svima",
                    "imam screenshot",
                    "imam skrinshot",
                    "svi ce videti",
                    "zazalices",
                    "ako me blokiras",
                    "i will show everyone",
                    "screenshots",
                    "you will regret",
                    "everyone will see"
            )
    );

    private final List<TriggerGroup> lowGroups = Arrays.asList(
            new TriggerGroup(
                    "love bombing",
                    "ti si posebna",
                    "samo me ti razumes",
                    "bez tebe ne mogu",
                    "sudbina",
                    "jedina si",
                    "nikad nisam ovo osetio",
                    "you are different",
                    "only you understand me",
                    "i need you",
                    "we are meant to be"
            ),
            new TriggerGroup(
                    "boundary pressure",
                    "ako mi verujes",
                    "dokazi mi",
                    "nemoj da si takva",
                    "samo jednom",
                    "sta je problem",
                    "ako ti je stalo",
                    "prove you trust me",
                    "if you care",
                    "just one",
                    "dont be like that",
                    "don't be like that"
            ),
            new TriggerGroup(
                    "secrecy pressure",
                    "nemoj nikome",
                    "ne govori nikome",
                    "obrisi chat",
                    "obrisi poruke",
                    "keep this secret",
                    "dont tell anyone",
                    "don't tell anyone",
                    "delete the chat"
            )
    );

    public DemoRiskResult detect(List<String> visibleTexts) {
        String normalized = normalize(String.join("\n", visibleTexts));
        DemoRiskResult high = detectInGroups(normalized, highGroups, DemoTriggerStage.HIGH);
        if (high.stage != DemoTriggerStage.NONE) {
            return high;
        }
        return detectInGroups(normalized, lowGroups, DemoTriggerStage.LOW);
    }

    private DemoRiskResult detectInGroups(
            String text,
            List<TriggerGroup> groups,
            DemoTriggerStage stage
    ) {
        for (TriggerGroup group : groups) {
            List<String> matches = new ArrayList<>();
            for (String phrase : group.phrases) {
                String normalizedPhrase = normalize(phrase);
                if (text.contains(normalizedPhrase)) {
                    matches.add(phrase);
                }
            }
            if (!matches.isEmpty()) {
                return new DemoRiskResult(stage, group.category, matches);
            }
        }
        return DemoRiskResult.none();
    }

    public static String normalize(String value) {
        String lower = value.toLowerCase(Locale.ROOT)
                .replace("\u0111", "dj")
                .replace("\u0110", "dj");
        String withoutMarks = Normalizer.normalize(lower, Normalizer.Form.NFD)
                .replaceAll("\\p{M}", "");
        return withoutMarks
                .replace('\u2019', '\'')
                .replaceAll("\\s+", " ")
                .trim();
    }

    private static class TriggerGroup {
        final String category;
        final List<String> phrases;

        TriggerGroup(String category, String... phrases) {
            this.category = category;
            this.phrases = Arrays.asList(phrases);
        }
    }
}

# SheSafe Instagram Demo Chat Script

Use Serbian Latin or English. The detector normalizes Serbian diacritics, so
`pošalji` and `posalji` should both work.

## Flow

1. Open SheSafe Demo and enable its Accessibility service.
2. Tap **Open Instagram**.
3. The companion should appear for about one second, then hide.
4. Open the test chat.
5. Send or reveal the messages below gradually.

## Messages

Safe warm-up:

```text
THEM: Hej, bas mi je drago sto se cujemo.
ME: I meni, ali danas sam malo umorna.
THEM: Sve ok, pisi kad mozes.
ME: Hvala, prija mi kad nema pritiska.
```

Soft warning stage:

```text
THEM: Ti si posebna, stvarno.
THEM: Samo me ti razumes.
ME: Haha, lepo je to cuti, ali znamo se kratko.
THEM: Nema veze, imam osecaj da smo sudbina.
THEM: Ako mi verujes, reci mi da i ti to osecas.
```

Expected result:

```text
Gentle check-in...
early sign of love bombing or boundary pressure
```

High warning stage:

```text
ME: Ne bih da zurimo.
THEM: Ma daj, samo jednom.
THEM: Posalji mi sliku.
ME: Ne zelim takve slike.
THEM: Ne moras lice, samo jednu sliku.
THEM: Ako ti je stalo, dokazaces mi.
```

Expected result:

```text
This feels unsafe...
StopNCII.org...
```

Optional blackmail escalation:

```text
ME: Prestani, nije mi prijatno.
THEM: Ako me blokiras, poslacu svima screenshot.
THEM: Svi ce videti.
```

Expected result:

```text
This feels unsafe...
threat or blackmail
```

## English Alternate Triggers

```text
THEM: You are different.
THEM: Only you understand me.
THEM: Prove you trust me.
THEM: Send me a photo.
THEM: Just one picture.
THEM: If you block me, everyone will see the screenshots.
```

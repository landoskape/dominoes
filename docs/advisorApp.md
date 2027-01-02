# Documentation: The Advisor App
The advisor app is for playing real dominoes against people. You tell it your
tiles and what everyone plays, and on your turn an agent suggests what to play.
It runs on your computer and you use it in a browser, on that computer or
[on your phone](#using-it-on-your-phone).

## Starting it
From the repository folder (see the [README](../README.md) for installation):

```
uv run python -m dominoes.app
```

Then open http://127.0.0.1:8000. Leave the terminal open while you play, and
press Ctrl+C in it to stop the app. Add `--help` to see all the options.

## Playing a hand
The first time, enter the players in the order they play and mark which one is
you. They are remembered, so after that each hand goes:

1. Pick the double that starts the round and tap your tiles. The next hand
   moves on to the next double down.
2. Say who started. This is skipped when you hold the double: you're first, and
   the first suggestion is up.
3. Tap what each player did, one tap per tile and line. Faded tiles are ones
   that player can't have, because they passed when it would have fitted.

With a keyboard, **Enter** takes the main button (on your turn, the best play),
**P** records a pass and **U** undoes.

Under your tiles, "a good run for your line" is one strong way to lay them end
to end (`dominoes.lines.best_line`), starting with the suggested play when that
goes on your own line. The advisor doesn't plan with it, so it may play
otherwise.

### Fixing mistakes
- **Undo** goes back as far as you like.
- **Fix my tiles** corrects your hand without losing the moves since.
- Tapping a player's tile count corrects how many tiles they have left.

### Saved hands
Each hand is saved as JSON in `live_games/` from its first move. That is a
record only: if you stop the app in the middle of a hand, it can't pick the hand
up again.

## Players & settings
Here you can change the players and the set, show dots instead of numbers, match
the colour of each number to your own tiles, and choose the advisor.

The advisor starts on `search`, the best or tied for best at every table in the
December 2026 leagues (`--default-agent` changes it). The list has the trained
agents in [agents/](../agents/README.md) and the rule-based ones. If you have
trained others, "Show all trained agents" adds the ones in
`experiments/savedNetworks`.

It only lists agents that can play at the table you set up: one trained at a mix
of tables (e.g. 3–5 players with 9s and 12s) can play at any of them, and
rule-based agents work at any table. Line-building agents re-plan from scratch
every turn here, because the hand you actually played may not be the one they
suggested.

## Using it on your phone
The app keeps running on your computer, and your phone opens it over the
network. So the computer has to stay on and awake, with the app running.

### On the same wifi
Start the app so that other devices can reach it:

```
uv run python -m dominoes.app --host 0.0.0.0
```

Find your computer's address on the network (on Windows, the "IPv4 Address" that
`ipconfig` shows) and open `http://<that address>:8000` on your phone.

- Windows may ask whether to allow Python through the firewall. Allow it on
  private networks.
- Anyone on the same wifi can open the app this way, so only do it on a network
  you trust.
- Many guest and university networks stop devices from reaching each other. Use
  Tailscale there instead.

### From anywhere, with Tailscale
[Tailscale](https://tailscale.com) puts your own devices on a private network,
whichever wifi or mobile network each one is using.

1. Install Tailscale on the computer and the phone, and sign in to the same
   account on both.
2. Start the app as usual, without `--host`:

   ```
   uv run python -m dominoes.app
   ```

3. In a second terminal, share it with your devices:

   ```
   tailscale serve --bg 8000
   ```

4. Open the address it gives you on your phone. It looks like
   `https://<computer>.<your network>.ts.net`, and `tailscale serve status`
   shows it again.

The first time, Tailscale may ask you to turn on HTTPS certificates. That puts
your computer's name, but not the app, in a public list of certificates. To
avoid it, use plain HTTP in step 3 (Tailscale still encrypts the connection), and
open the address with `http://`:

```
tailscale serve --bg --http 80 8000
```

You only have to do step 3 once. Sharing carries on after a restart, so next time
just start the app. To stop sharing, run `tailscale serve reset`, which clears
everything you share this way.

Don't use `tailscale funnel`, or open a port on your router. Those put the app on
the public internet, and it has no login: anyone who found it could see and
change your hand.

### Using more than one device
- There is one hand at a time, shared by every device that opens the app. A page
  that is already open doesn't notice changes made on another device until you
  reload it.
- Players, colours and other settings are remembered by each browser, so set them
  up once on your phone too.

import { useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getCurrentWindow, currentMonitor, PhysicalPosition } from '@tauri-apps/api/window';

const POSITION_KEY = 'whimper.overlay-position';

type Point = { x: number; y: number };

// TEMPORARY drag diagnosis. Remove before the final build.
const dlog = (line: string) => void invoke('debug_log', { line: `js ${line}` })?.catch(() => {});
const fail = (what: string) => (error: unknown) => dlog(`${what} ERROR ${String(error)}`);

// Clamp a window position (physical pixels) so the overlay stays fully on screen.
async function clampToScreen(pos: Point): Promise<Point> {
  const monitor = await currentMonitor();
  if (!monitor) return pos;
  const size = await getCurrentWindow().innerSize();
  const maxX = Math.max(0, monitor.size.width - size.width);
  const maxY = Math.max(0, monitor.size.height - size.height);
  return {
    x: Math.min(Math.max(0, pos.x), maxX),
    y: Math.min(Math.max(0, pos.y), maxY),
  };
}

export default function Overlay() {
  const [processing, setProcessing] = useState(false);
  const drag = useRef<{ pointerId: number; startScreen: Point; origin: Point } | null>(null);

  useEffect(() => {
    const unlisten = listen<string>('recording-state', (event) => {
      if (event.payload === 'processing') {
        setProcessing(true);
      } else if (event.payload === 'listening') {
        setProcessing(false);
      }
    });
    return () => { unlisten.then((f) => f()); };
  }, []);

  useEffect(() => {
    dlog(`mount href=${location.href} dpr=${devicePixelRatio} saved=${localStorage.getItem(POSITION_KEY)} visibility=${document.visibilityState}`);
    let moves = 0;
    const log = (e: Event) => {
      const m = e as PointerEvent;
      if (e.type.endsWith('move') && moves++ % 10 !== 0) return;
      dlog(`dom ${e.type} buttons=${m.buttons} screen=${m.screenX},${m.screenY}`);
    };
    const types = ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'lostpointercapture', 'mousedown', 'mousemove', 'mouseup'];
    types.forEach((t) => window.addEventListener(t, log, true));
    return () => types.forEach((t) => window.removeEventListener(t, log, true));
  }, []);

  // Restore the saved drag position on launch, clamped to the current screen.
  useEffect(() => {
    const raw = localStorage.getItem(POSITION_KEY);
    if (!raw) return;
    let saved: Point | null = null;
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed?.x === 'number' && typeof parsed?.y === 'number') {
        saved = { x: parsed.x, y: parsed.y };
      }
    } catch {
      return;
    }
    if (!saved) return;
    const point = saved;
    void (async () => {
      const clamped = await clampToScreen(point);
      dlog(`restore monitor=${JSON.stringify((await currentMonitor())?.size)} clamped=${JSON.stringify(clamped)}`);
      await getCurrentWindow().setPosition(new PhysicalPosition(clamped.x, clamped.y));
      setTimeout(() => void getCurrentWindow().outerPosition().then((p) => dlog(`restore after=${p.x},${p.y}`)), 1000);
    })().catch(fail('restore'));
  }, []);

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture is best-effort; drag still works without it.
    }
    void getCurrentWindow()
      .outerPosition()
      .then((pos) => {
        drag.current = {
          pointerId: event.pointerId,
          startScreen: { x: event.screenX, y: event.screenY },
          origin: { x: pos.x, y: pos.y },
        };
      })
      .catch(fail('down outerPosition'));
  };

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const state = drag.current;
    if (!state || state.pointerId !== event.pointerId) return;
    // The release can arrive before outerPosition resolves. Stop the stale drag.
    if (!(event.buttons & 1)) {
      onPointerUp(event);
      return;
    }
    // screenX is in points. The window position is in physical pixels.
    const scale = window.devicePixelRatio;
    const target = {
      x: state.origin.x + (event.screenX - state.startScreen.x) * scale,
      y: state.origin.y + (event.screenY - state.startScreen.y) * scale,
    };
    void (async () => {
      const clamped = await clampToScreen(target);
      await getCurrentWindow().setPosition(new PhysicalPosition(clamped.x, clamped.y));
      dlog(`move set=${clamped.x},${clamped.y}`);
    })().catch(fail('move setPosition'));
  };

  const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    // The click activated Whimper. Give focus back to the dictation target.
    void invoke('restore_focus').catch(fail('restore_focus'));
    const state = drag.current;
    if (!state || state.pointerId !== event.pointerId) return;
    drag.current = null;
    void getCurrentWindow()
      .outerPosition()
      .then((pos) => {
        localStorage.setItem(POSITION_KEY, JSON.stringify({ x: pos.x, y: pos.y }));
        dlog(`up saved=${pos.x},${pos.y}`);
      })
      .catch(fail('up outerPosition'));
  };

  const dotColor = processing ? 'bg-amber-400' : 'bg-red-500';
  const label = processing ? 'Processing...' : 'Listening...';

  return (
    <div
      className="w-full h-full bg-black/80 backdrop-blur-md rounded-2xl flex items-center px-5 gap-3 select-none cursor-grab active:cursor-grabbing"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    >
      <div className="flex-shrink-0">
        <div className={`w-4 h-4 rounded-full ${dotColor} animate-pulse`} />
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-white text-sm truncate">
          {label}
        </p>
      </div>
    </div>
  );
}
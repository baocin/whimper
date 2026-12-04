import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, act, waitFor } from '@testing-library/react';
import App from '../../src/App';

const handlers: Record<string, (e: { payload: unknown }) => void> = {};

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn((cmd: string) =>
    cmd === 'check_health'
      ? Promise.resolve({ microphone_available: true, accessibility_granted: true })
      : Promise.resolve({ kind: 'ready' }),
  ),
}));

vi.mock('@tauri-apps/api/event', () => ({
  listen: vi.fn((name: string, cb: (e: { payload: unknown }) => void) => {
    handlers[name] = cb;
    return Promise.resolve(() => {});
  }),
}));

describe('App backend error events', () => {
  beforeEach(() => {
    for (const k of Object.keys(handlers)) delete handlers[k];
  });

  it.each([
    ['mic-error', 'Microphone error: device busy'],
    ['model-load-error', 'Model failed to load: bad weights'],
  ])('shows a warning for %s', async (name, expected) => {
    render(<App />);
    await waitFor(() => expect(handlers[name]).toBeDefined());
    const payload = expected.split(': ')[1];
    act(() => handlers[name]({ payload }));
    expect(await screen.findByText(expected)).toBeInTheDocument();
  });
});

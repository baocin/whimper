import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, act, fireEvent } from '@testing-library/react';
import Overlay from '../../src/components/Overlay';

// Mock Tauri APIs
vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(() => Promise.resolve()),
}));

vi.mock('@tauri-apps/api/event', () => ({
  listen: vi.fn(() => Promise.resolve(() => {})),
}));

// jsdom under Node 26 does not expose localStorage, so stub it in tests.
const storageStub = new Map<string, string>();
vi.stubGlobal('localStorage', {
  getItem: (key: string) => (storageStub.has(key) ? storageStub.get(key) : null),
  setItem: (key: string, value: string) => { storageStub.set(key, String(value)); },
  removeItem: (key: string) => { storageStub.delete(key); },
  clear: () => { storageStub.clear(); },
});

const { mockWindow } = vi.hoisted(() => ({
  mockWindow: {
    outerPosition: vi.fn(() => Promise.resolve({ x: 300, y: 100 })),
    setPosition: vi.fn(() => Promise.resolve()),
    innerSize: vi.fn(() => Promise.resolve({ width: 400, height: 80 })),
    currentMonitor: vi.fn(() =>
      Promise.resolve({ size: { width: 1920, height: 1080 }, scaleFactor: 1 }),
    ),
  },
}));

vi.mock('@tauri-apps/api/window', () => ({
  getCurrentWindow: vi.fn(() => mockWindow),
  currentMonitor: vi.fn(() => mockWindow.currentMonitor()),
  PhysicalPosition: class PhysicalPosition {
    constructor(public x: number, public y: number) {}
  },
}));

async function pointerDrag(element: HTMLElement, dx: number, dy: number) {
  fireEvent.pointerDown(element, { button: 0, screenX: 0, screenY: 0, pointerId: 1 });
  // Let the component read the window origin before the drag events arrive.
  await act(async () => {});
  fireEvent.pointerMove(element, { buttons: 1, screenX: dx, screenY: dy, pointerId: 1 });
  fireEvent.pointerUp(element, { screenX: dx, screenY: dy, pointerId: 1 });
  await act(async () => {});
}

describe('Overlay', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    storageStub.clear();
    mockWindow.outerPosition.mockResolvedValue({ x: 300, y: 100 });
    mockWindow.setPosition.mockResolvedValue(undefined);
    mockWindow.innerSize.mockResolvedValue({ width: 400, height: 80 });
    mockWindow.currentMonitor.mockResolvedValue({
      size: { width: 1920, height: 1080 },
      scaleFactor: 1,
    });
  });

  it('renders listening state by default', () => {
    render(<Overlay />);
    expect(screen.getByText('Listening...')).toBeInTheDocument();
  });

  it('shows processing state from the backend', async () => {
    const { listen } = await import('@tauri-apps/api/event');
    render(<Overlay />);
    act(() => {
      for (const [event, callback] of vi.mocked(listen).mock.calls) {
        if (event === 'recording-state') {
          callback({ event, id: 1, payload: 'processing' });
        }
      }
    });
    expect(screen.getByText('Processing...')).toBeInTheDocument();
  });

  it('has a pulsing mic indicator', () => {
    const { container } = render(<Overlay />);
    const pulse = container.querySelector('.animate-pulse');
    expect(pulse).toBeInTheDocument();
  });

  it('moves the window while dragging and persists the position', async () => {
    const { container } = render(<Overlay />);
    const overlay = container.firstElementChild as HTMLElement;
    await pointerDrag(overlay, 50, 10);
    expect(mockWindow.setPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 350, y: 110 }),
    );
    expect(localStorage.getItem('whimper.overlay-position')).toBe(
      JSON.stringify({ x: 350, y: 110 }),
    );
  });

  it('scales the pointer delta on Retina and returns focus on release', async () => {
    const { invoke } = await import('@tauri-apps/api/core');
    vi.stubGlobal('devicePixelRatio', 2);
    const { container } = render(<Overlay />);
    await pointerDrag(container.firstElementChild as HTMLElement, 50, 10);
    expect(mockWindow.setPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 400, y: 120 }),
    );
    expect(invoke).toHaveBeenCalledWith('restore_focus');
    vi.stubGlobal('devicePixelRatio', 1);
  });

  it('restores a saved position clamped to the screen on mount', async () => {
    localStorage.setItem(
      'whimper.overlay-position',
      JSON.stringify({ x: 5000, y: -20 }),
    );
    render(<Overlay />);
    await act(async () => {});
    // 1920 - 400 = 1520 max x, and y clamps to 0
    expect(mockWindow.setPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 1520, y: 0 }),
    );
  });

  it('ignores a corrupt saved position', async () => {
    localStorage.setItem('whimper.overlay-position', 'not-json');
    render(<Overlay />);
    await act(async () => {});
    expect(mockWindow.setPosition).not.toHaveBeenCalled();
  });

  it('saves a fractional drag and restores it on the next start', async () => {
    // Real Retina input gives fractional screenX/Y; set_position takes integers only.
    vi.stubGlobal('devicePixelRatio', 2);
    let position = { x: 300, y: 100 };
    mockWindow.outerPosition.mockImplementation(() => Promise.resolve(position));
    mockWindow.setPosition.mockImplementation((next?: { x: number; y: number }) => {
      if (!next || !Number.isInteger(next.x) || !Number.isInteger(next.y)) {
        return Promise.reject(new Error('expected i32'));
      }
      position = { x: next.x, y: next.y };
      return Promise.resolve();
    });

    const first = render(<Overlay />);
    await pointerDrag(first.container.firstElementChild as HTMLElement, 50.1015625, 10.3);
    first.unmount();
    expect(position).toEqual({ x: 400, y: 121 });

    mockWindow.setPosition.mockClear();
    render(<Overlay />);
    await act(async () => {});
    expect(mockWindow.setPosition).toHaveBeenCalledWith(
      expect.objectContaining({ x: 400, y: 121 }),
    );
    vi.stubGlobal('devicePixelRatio', 1);
  });
});

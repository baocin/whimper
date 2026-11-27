import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { invoke } from '@tauri-apps/api/core';
import DownloadScreen from '../../src/components/DownloadScreen';
import type { ModelStatus } from '../../src/types';

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(() => Promise.resolve()),
}));

vi.mock('@tauri-apps/api/event', () => ({
  listen: vi.fn(() => Promise.resolve(() => {})),
}));

describe('DownloadScreen', () => {
  const mockOnStatusChange = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('shows download button when not downloaded', () => {
    const status: ModelStatus = { kind: 'not_downloaded' };
    render(<DownloadScreen modelStatus={status} onStatusChange={mockOnStatusChange} healthWarnings={[]} onDismissWarnings={vi.fn()} />);
    expect(screen.getByText('Download Model')).toBeInTheDocument();
    expect(screen.getByText(/662 MB/)).toBeInTheDocument();
  });

  it('shows progress bar when downloading', () => {
    const status: ModelStatus = { kind: 'downloading', progress: 0.5, speed_mbps: 10.2 };
    render(<DownloadScreen modelStatus={status} onStatusChange={mockOnStatusChange} healthWarnings={[]} onDismissWarnings={vi.fn()} />);
    expect(screen.getByText('50%')).toBeInTheDocument();
    expect(screen.getByText('10.2 MB/s')).toBeInTheDocument();
    expect(screen.getByText('Cancel')).toBeInTheDocument();
  });

  it('shows loading spinner when model is loading', () => {
    const status: ModelStatus = { kind: 'loading' };
    render(<DownloadScreen modelStatus={status} onStatusChange={mockOnStatusChange} healthWarnings={[]} onDismissWarnings={vi.fn()} />);
    expect(screen.getByText('Loading model...')).toBeInTheDocument();
  });

  it('shows error with retry button', () => {
    const status: ModelStatus = { kind: 'error', message: 'Network error' };
    render(<DownloadScreen modelStatus={status} onStatusChange={mockOnStatusChange} healthWarnings={[]} onDismissWarnings={vi.fn()} />);
    expect(screen.getByText('Network error')).toBeInTheDocument();
    expect(screen.getByText('Retry Download')).toBeInTheDocument();
  });

  it('calls invoke on download button click', async () => {
    const status: ModelStatus = { kind: 'not_downloaded' };
    render(<DownloadScreen modelStatus={status} onStatusChange={mockOnStatusChange} healthWarnings={[]} onDismissWarnings={vi.fn()} />);
    fireEvent.click(screen.getByText('Download Model'));
    expect(mockOnStatusChange).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'downloading' }),
    );
  });

  it('logs the transcript after the Copy button writes the clipboard', async () => {
    const writeText = vi.fn(() => Promise.resolve());
    Object.assign(navigator, { clipboard: { writeText } });
    vi.mocked(invoke).mockImplementation((cmd) =>
      Promise.resolve(cmd === 'pick_and_transcribe_file' ? 'héllo 世界' : null),
    );

    render(<DownloadScreen modelStatus={{ kind: 'ready' }} onStatusChange={mockOnStatusChange} healthWarnings={[]} onDismissWarnings={vi.fn()} />);
    fireEvent.click(screen.getByText('Transcribe File...'));
    fireEvent.click(await screen.findByText('Copy to Clipboard'));

    await waitFor(() =>
      expect(invoke).toHaveBeenCalledWith('log_copied_text', { text: 'héllo 世界' }),
    );
    expect(writeText).toHaveBeenCalledWith('héllo 世界');
  });
});

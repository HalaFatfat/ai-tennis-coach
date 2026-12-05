"""Local manual stroke annotation. Run with python -m demo.annotate --help."""

import argparse
import shutil
import subprocess
import time
import tkinter as tk
from collections import OrderedDict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from demo.annotation_session import (
    AnnotationSession, Interval, TABLES, probe_video, recording_for, session_directory, source_sha256,
)
from models.families import FAMILIES


class VideoReader:
    """Decode in presentation order so a VFR seek cannot land on a neighboring frame."""

    def __init__(self, path, timeline):
        self.path = Path(path)
        self.timeline = timeline
        self.source_stat = self.file_identity()
        self.capture = None
        self.cache = OrderedDict()
        self.next_frame = 0
        self.reopen()

    def reopen(self):
        self.close()
        self.capture = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not self.capture.isOpened():
            raise ValueError(f'Cannot open {self.path}')
        self.next_frame = 0

    def close(self):
        if self.capture is not None:
            self.capture.release()

    def file_identity(self):
        info = self.path.stat()
        return info.st_size, info.st_mtime_ns, info.st_ino

    def verify_source(self):
        if self.file_identity() != self.source_stat:
            raise ValueError('Source video changed during this session. Reopen it before continuing')

    def read(self, frame):
        self.verify_source()
        if not 0 <= frame < len(self.timeline.timestamps):
            raise ValueError('Frame is outside the video')
        if frame in self.cache:
            self.cache.move_to_end(frame)
            return self.cache[frame]
        if frame < self.next_frame:
            self.reopen()
        while self.next_frame <= frame:
            ok, pixels = self.capture.read()
            if not ok:
                self.close()
                raise ValueError(f'Decode stopped at frame {self.next_frame}')
            expected = self.timeline.timestamps[self.next_frame] - self.timeline.stream_start
            actual = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not abs(actual - expected) <= 1e-6:
                self.close()
                raise ValueError(f'Decoder timestamp mismatch at frame {self.next_frame}: '
                                 f'{actual:.6f} s versus {expected:.6f} s')
            self.next_frame += 1
        if self.next_frame == len(self.timeline.timestamps) and self.capture.grab():
            raise ValueError('Decoder has more frames than the FFprobe timeline')
        height, width = pixels.shape[:2]
        scale = min(1.0, 900 / width, 515 / height)
        if scale < 1:
            pixels = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))),
                                interpolation=cv2.INTER_AREA)
        preview = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        self.cache[frame] = preview
        if len(self.cache) > 48:
            self.cache.popitem(last=False)
        return preview


class Annotator:
    def __init__(self, root, reader, session, recovered):
        self.root, self.reader, self.session = root, reader, session
        self.timeline = session.timeline
        self.frame = session.frame
        self.play_task = self.save_task = None
        self.play_start = None
        self.photo = None
        self.kind = tk.StringVar(value='strokes')
        self.label = tk.StringVar(value=FAMILIES[0])
        self.speed = tk.StringVar(value='1.0')
        self.start = tk.StringVar()
        self.end = tk.StringVar()
        self.seek_frame = tk.StringVar()
        self.seek_time = tk.StringVar()
        self.status = tk.StringVar(value='Session recovered' if recovered else 'Ready')
        self.position = tk.StringVar()

        root.title(f'D1 annotation · {session.recording.dataset_version} / {session.recording.recording_id}')
        root.minsize(940, 650)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.screen = tk.Label(root, background='#151a21')
        self.screen.grid(row=0, column=0, columnspan=2, sticky='nsew')
        controls = ttk.Frame(root, padding=6)
        controls.grid(row=1, column=0, columnspan=2, sticky='ew')
        self.play_button = ttk.Button(controls, text='Play', command=self.toggle)
        self.play_button.pack(side='left')
        self.button(controls, '−1 frame', lambda: self.step(-1))
        self.button(controls, '+1 frame', lambda: self.step(1))
        speed = ttk.Combobox(controls, textvariable=self.speed, values=('0.25', '0.5', '1.0'),
                             width=5, state='readonly')
        speed.pack(side='left', padx=4)
        speed.bind('<<ComboboxSelected>>', lambda _: self.pause())
        self.seek_control(controls, 'Frame', self.seek_frame, self.go_frame)
        self.seek_control(controls, 'PTS (s)', self.seek_time, self.go_time)
        ttk.Label(controls, textvariable=self.position).pack(side='right')

        self.timeline_view = tk.Canvas(root, height=90, background='#18202a', highlightthickness=0)
        self.timeline_view.grid(row=2, column=0, columnspan=2, sticky='ew', padx=6)
        self.timeline_view.bind('<Configure>', lambda _: self.draw_timeline())
        self.timeline_view.bind('<Button-1>', self.timeline_click)

        edit = ttk.Frame(root, padding=6)
        edit.grid(row=3, column=0, columnspan=2, sticky='ew')
        kind = ttk.Combobox(edit, textvariable=self.kind, values=tuple(TABLES), width=11, state='readonly')
        kind.pack(side='left')
        kind.bind('<<ComboboxSelected>>', lambda _: self.refresh_rows())
        ttk.Combobox(edit, textvariable=self.label, values=FAMILIES, width=17,
                     state='readonly').pack(side='left', padx=4)
        self.bound_control(edit, 'Start', self.start, lambda: self.mark(self.start))
        self.bound_control(edit, 'End (exclusive)', self.end, lambda: self.mark(self.end))
        self.button(edit, 'Add', lambda: self.edit_interval('add'))
        self.button(edit, 'Update', lambda: self.edit_interval('update'))
        self.button(edit, 'Delete', lambda: self.edit_interval('delete'))

        table = ttk.Frame(root, padding=(6, 0))
        table.grid(row=4, column=0, sticky='ew')
        table.columnconfigure(0, weight=1)
        columns = ('start', 'end', 'start_time', 'end_time', 'label')
        self.rows = ttk.Treeview(table, columns=columns, show='headings', height=4, selectmode='browse')
        for key, title in zip(columns, ('Start', 'End (exclusive)', 'Start PTS (s)', 'End PTS (s)', 'Stroke')):
            self.rows.heading(key, text=title)
            self.rows.column(key, width=100, anchor='center')
        self.rows.grid(row=0, column=0, sticky='ew')
        scrollbar = ttk.Scrollbar(table, orient='vertical', command=self.rows.yview)
        scrollbar.grid(row=0, column=1, sticky='ns')
        self.rows.configure(yscrollcommand=scrollbar.set)
        self.rows.bind('<<TreeviewSelect>>', self.select_row)

        files = ttk.Frame(root, padding=6)
        files.grid(row=4, column=1, sticky='ne')
        ttk.Button(files, text='Export CSVs', command=self.export).pack(fill='x')
        ttk.Button(files, text='Reload CSVs…', command=self.reload).pack(fill='x', pady=4)
        ttk.Label(root, textvariable=self.status, padding=6).grid(row=5, column=0, columnspan=2, sticky='w')

        keys = {'<space>': self.toggle, '<Left>': lambda: self.step(-1), '<Right>': lambda: self.step(1),
                '<i>': lambda: self.mark(self.start), '<o>': lambda: self.mark(self.end),
                '<Shift-O>': lambda: self.mark(self.end, offset=1),
                '<Delete>': lambda: self.edit_interval('delete'), '<Control-s>': self.export}
        for number, family in enumerate(FAMILIES, 1):
            keys[f'<Key-{number}>'] = lambda value=family: self.label.set(value)
        for key, callback in keys.items():
            root.bind(key, lambda event, fn=callback: self.shortcut(event, fn))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh_rows()
        self.show(self.frame)
        self.screen.focus_set()

    @staticmethod
    def button(parent, title, command):
        ttk.Button(parent, text=title, command=command).pack(side='left', padx=3)

    def seek_control(self, parent, title, value, command):
        ttk.Label(parent, text=title).pack(side='left', padx=(5, 1))
        entry = ttk.Entry(parent, textvariable=value, width=9)
        entry.pack(side='left')
        entry.bind('<Return>', lambda _: command())
        self.button(parent, 'Go', command)

    def bound_control(self, parent, title, value, command):
        self.button(parent, title, command)
        ttk.Entry(parent, textvariable=value, width=7).pack(side='left')

    def shortcut(self, event, callback):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)) and not event.state & 4:
            return
        callback()
        return 'break'

    def show(self, frame):
        image = self.reader.read(frame)
        self.photo = ImageTk.PhotoImage(image)
        self.screen.configure(image=self.photo)
        self.frame = frame
        self.position.set(f'{frame}/{self.session.recording.frame_count - 1}  ·  PTS {self.timeline.timestamps[frame]:.6f} s')
        self.draw_timeline()

    def seek(self, frame):
        self.pause()
        try:
            if not 0 <= frame < self.session.recording.frame_count:
                raise ValueError('Frame is outside the video')
            self.show(frame)
            self.queue_save()
            self.screen.focus_set()
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))

    def go_frame(self):
        try:
            self.seek(int(self.seek_frame.get()))
        except ValueError:
            self.status.set('Enter an integer frame index')

    def go_time(self):
        try:
            timestamp = float(self.seek_time.get())
            if not self.timeline.timestamps[0] <= timestamp < self.timeline.end_time:
                raise ValueError
            self.seek(self.timeline.frame_at(timestamp))
        except ValueError:
            self.status.set('Enter a presentation timestamp within the video')

    def step(self, offset):
        self.seek(max(0, min(self.frame + offset, self.session.recording.frame_count - 1)))

    def toggle(self):
        if self.play_task is not None:
            self.pause()
        elif self.frame < self.session.recording.frame_count - 1:
            self.play_start = (time.monotonic(), self.timeline.timestamps[self.frame])
            self.play_button.configure(text='Pause')
            self.schedule_next()

    def schedule_next(self):
        next_frame = self.frame + 1
        if next_frame >= self.session.recording.frame_count:
            self.pause()
            return
        clock, pts = self.play_start
        target = clock + (self.timeline.timestamps[next_frame] - pts) / float(self.speed.get())
        delay = max(1, round((target - time.monotonic()) * 1000))
        self.play_task = self.root.after(delay, self.advance)

    def advance(self):
        self.play_task = None
        try:
            self.show(self.frame + 1)
            if self.save_task is None:
                self.save_task = self.root.after(1000, self.save_position)
            self.schedule_next()
        except (OSError, ValueError) as exc:
            self.pause()
            self.status.set(str(exc))

    def pause(self):
        if self.play_task is not None:
            self.root.after_cancel(self.play_task)
            self.play_task = None
        self.play_button.configure(text='Play')
        self.queue_save()

    def queue_save(self):
        if self.save_task is not None:
            self.root.after_cancel(self.save_task)
        self.save_task = self.root.after(350, self.save_position)

    def save_position(self):
        self.save_task = None
        if self.frame != self.session.frame:
            try:
                self.session.save(frame=self.frame)
            except (OSError, ValueError) as exc:
                self.status.set(f'Autosave failed: {exc}')

    def mark(self, field, offset=0):
        self.pause()
        field.set(str(self.frame + offset))
        self.screen.focus_set()

    def edit_interval(self, action):
        self.pause()
        selected = self.rows.selection()
        if action != 'add' and not selected:
            self.status.set('Select an interval first')
            return
        if action == 'delete' and not messagebox.askyesno('Delete interval', 'Delete the selected interval?'):
            return
        try:
            self.reader.verify_source()
            kind = self.kind.get()
            item = None if action == 'delete' else Interval(int(self.start.get()), int(self.end.get()),
                                                             self.label.get() if kind == 'strokes' else '')
            self.session.change(kind, item, None if action == 'add' else int(selected[0]), frame=self.frame)
            self.refresh_rows()
            self.start.set('')
            self.end.set('')
            self.status.set('Interval change autosaved')
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))

    def refresh_rows(self):
        self.rows.delete(*self.rows.get_children())
        for i, item in enumerate(self.session.tables[self.kind.get()]):
            start, end = item.start_frame, item.end_frame
            self.rows.insert('', 'end', iid=str(i), values=(start, end,
                             f'{self.timeline.boundary_time(start):.6f}',
                             f'{self.timeline.boundary_time(end):.6f}', item.stroke_type))
        self.draw_timeline()

    def select_row(self, _):
        selected = self.rows.selection()
        if selected:
            item = self.session.tables[self.kind.get()][int(selected[0])]
            self.start.set(str(item.start_frame))
            self.end.set(str(item.end_frame))
            if item.stroke_type:
                self.label.set(item.stroke_type)

    def draw_timeline(self):
        canvas = self.timeline_view
        canvas.delete('all')
        origin = self.timeline.timestamps[0]
        width = max(1, canvas.winfo_width() - 90)

        def x(frame):
            return 88 + width * (self.timeline.boundary_time(frame) - origin) / (self.timeline.end_time - origin)

        for row, (kind, color) in enumerate(zip(TABLES, ('#62b9f2', '#60c48c', '#ef8c75'))):
            top = 8 + row * 26
            canvas.create_text(8, top + 8, text=kind.capitalize(), anchor='w', fill='white')
            canvas.create_rectangle(88, top, width + 88, top + 16, fill='#303944', outline='')
            for item in self.session.tables[kind]:
                canvas.create_rectangle(x(item.start_frame), top, max(x(item.start_frame) + 1, x(item.end_frame)),
                                        top + 16, fill=color, outline='')
        canvas.create_line(x(self.frame), 3, x(self.frame), 85, fill='white', width=2)

    def timeline_click(self, event):
        fraction = max(0.0, min(1.0, (event.x - 88) / max(1, self.timeline_view.winfo_width() - 90)))
        start = self.timeline.timestamps[0]
        self.seek(self.timeline.frame_at(start + fraction * (self.timeline.end_time - start)))

    def export(self):
        try:
            self.reader.verify_source()
            if source_sha256(self.reader.path) != self.session.recording.sha256:
                raise ValueError('Source video checksum changed during this session')
            self.session.export_csv()
            self.status.set(f'Four CSVs exported to {self.session.folder}')
        except (OSError, ValueError) as exc:
            self.status.set(f'Export failed: {exc}')

    def reload(self):
        self.pause()
        folder = filedialog.askdirectory(initialdir=self.session.folder)
        if not folder or not messagebox.askyesno('Reload CSVs', 'Replace current intervals with the selected CSVs?'):
            return
        try:
            self.reader.verify_source()
            self.session.reload_csv(folder)
            self.refresh_rows()
            self.status.set('CSVs loaded and autosaved')
        except (TypeError, ValueError, OSError) as exc:
            self.status.set(f'Reload failed: {exc}')

    def close(self):
        self.pause()
        try:
            self.session.save(frame=self.frame)
        except (OSError, ValueError) as exc:
            messagebox.showerror('Autosave failed', str(exc))
            return
        self.reader.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--collection-root', required=True, type=Path)
    parser.add_argument('--dataset-version', required=True)
    parser.add_argument('--recording-id', required=True)
    parser.add_argument('--player-id', default='', help='Operator-verified player ID; leave blank until verified')
    parser.add_argument('--camera-angle', default='')
    parser.add_argument('--source-url', default='')
    parser.add_argument('--source-group-id', default='')
    parser.add_argument('--reuse-permission', choices=('unknown', 'pending', 'confirmed', 'denied'), default='unknown')
    parser.add_argument('--ffprobe', default=shutil.which('ffprobe') or 'ffprobe')
    args = parser.parse_args()
    try:
        timeline = probe_video(args.video, args.ffprobe)
        recording = recording_for(args.video, args.collection_root, args.dataset_version, args.recording_id,
                                  timeline, player_id=args.player_id, camera_angle=args.camera_angle,
                                  source_url=args.source_url, source_group_id=args.source_group_id,
                                  reuse_permission=args.reuse_permission)
        folder = session_directory(args.collection_root, recording.dataset_version, recording.recording_id)
        session = AnnotationSession(folder, recording, timeline)
        with session.writer_lock():
            recovered = session.restore()
            reader = VideoReader(args.video, timeline)
            try:
                root = tk.Tk()
                Annotator(root, reader, session, recovered)
                root.mainloop()
            finally:
                reader.close()
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f'FFprobe failed: {exc.stderr.strip()}\n')
    except (OSError, ValueError, KeyError, tk.TclError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()

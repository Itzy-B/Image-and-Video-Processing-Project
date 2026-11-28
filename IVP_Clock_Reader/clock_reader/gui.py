from __future__ import annotations

import csv
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from .analysis import analyze_image
from .evaluation import time_error, tolerance_score, summarize, time_minutes
from .time_reader import load_labels, find_image, IMAGE_EXTENSIONS
from .dataset import load_ids, image_paths, write_submission


class ClockReaderApp:
    def __init__(self, root):
        self.root = root
        root.title('IVP Clock Reader')
        root.geometry('1180x790')
        root.minsize(1050, 650)
        self.results = {}
        self.labels = {}
        self.errors = {}
        self.jobs = queue.Queue()
        self.busy = False
        self.active = None
        self.total = 0
        self.done = 0
        self.missing = 0
        self.submission_jobs = []

        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(root, padding=10)
        toolbar.grid(row=0, column=0, sticky='ew')
        self.buttons = []
        for text, command in [('Open images', self.open_images), ('Open folder', self.open_folder),
                              ('Evaluate dataset', self.open_dataset), ('Kaggle test', self.open_test),
                              ('Export Kaggle', self.export_kaggle), ('Export results', self.export),
                              ('Clear', self.clear)]:
            button = ttk.Button(toolbar, text=text, command=command)
            button.pack(side='left', padx=(0, 8))
            self.buttons.append(button)
        self.progress = ttk.Label(toolbar, text='Select an image to begin')
        self.progress.pack(side='right')

        main = ttk.Panedwindow(root, orient='horizontal')
        main.grid(row=1, column=0, sticky='nsew', padx=10)
        left = ttk.Frame(main, padding=5)
        right = ttk.Frame(main, padding=8)
        main.add(left, weight=2)
        main.add(right, weight=3)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.table = ttk.Treeview(left, columns=('file', 'prediction', 'actual', 'error', 'score'), show='headings', selectmode='browse')
        for col, text, width in [('file','Image',130), ('prediction','Read',65), ('actual','Actual',65), ('error','Error',55), ('score','Score',55)]:
            self.table.heading(col, text=text)
            self.table.column(col, width=width, minwidth=45, stretch=(col=='file'))
        self.table.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(left, orient='vertical', command=self.table.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind('<<TreeviewSelect>>', self.select)
        self.summary = ttk.Label(left, text='No labelled images evaluated.', justify='left', padding=(0,12))
        self.summary.grid(row=1, column=0, sticky='w')

        self.prediction = ttk.Label(right, text='--:--', font=('Segoe UI', 30, 'bold'))
        self.prediction.pack(anchor='w')
        self.detail = ttk.Label(right, text='No image selected', justify='left', wraplength=580)
        self.detail.pack(anchor='w', pady=(0,8))
        actual_row = ttk.Frame(right)
        actual_row.pack(fill='x', pady=(0,8))
        ttk.Label(actual_row, text='Actual time (hh:mm):').pack(side='left')
        self.actual = ttk.Entry(actual_row, width=12)
        self.actual.pack(side='left', padx=6)
        ttk.Button(actual_row, text='Score image', command=self.set_actual).pack(side='left')
        self.actual.bind('<Return>', lambda event: self.set_actual())
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill='both', expand=True)
        self.previews = []
        for name in ['Detected hands', 'Original / circle', 'Edges']:
            frame = ttk.Frame(self.tabs)
            label = ttk.Label(frame, anchor='center')
            label.pack(fill='both', expand=True)
            self.tabs.add(frame, text=name)
            self.previews.append(label)
        self.tabs.bind('<<NotebookTabChanged>>', lambda event: self.draw_preview())
        self.tabs.bind('<Configure>', lambda event: self.schedule_preview())
        self.preview_job = None
        self.root.after(50, self.poll)

    def schedule_preview(self):
        if self.preview_job:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(120, self.draw_preview)

    def open_images(self):
        paths = filedialog.askopenfilenames(filetypes=[('Images', '*.jpg *.jpeg *.png *.bmp'), ('All files', '*')])
        if paths:
            self.start([(Path(p), None) for p in paths])

    def open_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.start([(p, None) for p in sorted(Path(folder).iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])

    def open_dataset(self):
        folder = filedialog.askdirectory(title='Select image folder')
        if not folder:
            return
        labels = filedialog.askopenfilename(title='Select labels CSV', filetypes=[('CSV','*.csv')])
        if not labels:
            return
        try:
            pairs = load_labels(Path(labels))
            jobs = []
            missing = 0
            for image_id, actual in pairs:
                time_minutes(actual)
                path = find_image(Path(folder), image_id)
                if path is None:
                    missing += 1
                else:
                    jobs.append((path, actual))
            self.start(jobs, missing)
        except Exception as error:
            messagebox.showerror('Dataset', str(error))

    def open_test(self):
        folder = filedialog.askdirectory(title='Select extracted test image folder')
        if not folder:
            return
        csv_path = filedialog.askopenfilename(title='Select test.csv', filetypes=[('CSV', '*.csv')])
        if not csv_path:
            return
        try:
            ids = load_ids(csv_path)
            paths = image_paths(folder, ids)
            self.submission_jobs = list(zip(ids, [str(p.resolve()) for p in paths]))
            self.start([(p, None) for p in paths])
        except Exception as error:
            messagebox.showerror('Kaggle test', str(error))

    def export_kaggle(self):
        if not self.submission_jobs:
            messagebox.showinfo('Kaggle', 'Open the test dataset first using Kaggle test.')
            return
        rows = []
        for image_id, key in self.submission_jobs:
            result = self.results.get(key)
            if result is None:
                messagebox.showerror('Kaggle', f'Image not processed: {image_id}')
                return
            rows.append((image_id, result.prediction))
        filename = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV','*.csv')], initialfile='submission.csv')
        if filename:
            try:
                write_submission(filename, rows)
                messagebox.showinfo('Kaggle', f'Saved {len(rows)} predictions.')
            except Exception as error:
                messagebox.showerror('Kaggle', str(error))

    def start(self, jobs, missing=0):
        if self.busy:
            return
        if not jobs:
            messagebox.showinfo('Images', f'No images found. Missing: {missing}')
            return
        self.busy = True
        self.total, self.done = len(jobs), 0
        self.missing += missing
        for button in self.buttons:
            button.configure(state='disabled')
        self.progress.configure(text=f'Processing 0 / {self.total}')
        def worker():
            for path, actual in jobs:
                try:
                    result = analyze_image(path)
                    # Keep only a display-sized original for large batches.
                    h, w = result.original.shape[:2]
                    if max(h, w) > 900:
                        factor = 900/max(h,w)
                        # Store a ready-to-display overlay before reducing the original.
                        result.display_original = cv2.resize(result.original_overlay(), (round(w*factor), round(h*factor)), interpolation=cv2.INTER_AREA)
                        result.original = None
                    self.jobs.put((str(path.resolve()), result, actual, None))
                except Exception as error:
                    self.jobs.put((str(path.resolve()), None, actual, str(error)))
            self.jobs.put(None)
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                item = self.jobs.get_nowait()
                if item is None:
                    self.busy = False
                    for button in self.buttons:
                        button.configure(state='normal')
                    self.progress.configure(text=f'Finished: {self.done}/{self.total}')
                    continue
                key, result, actual, error = item
                self.done += 1
                self.progress.configure(text=f'Processing {self.done} / {self.total}')
                self.results[key] = result
                if actual is not None:
                    self.labels[key] = actual
                if error:
                    self.errors[key] = error
                else:
                    self.errors.pop(key, None)
                self.update_row(key)
                if self.active is None:
                    self.table.selection_set(key)
                    self.select()
                self.update_summary()
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def row_data(self, key):
        result = self.results[key]
        actual = self.labels.get(key, '')
        predicted = result.prediction if result else ''
        error = time_error(predicted, actual) if predicted and actual else None
        return predicted, actual, error, tolerance_score(error) if error is not None else None

    def update_row(self, key):
        pred, actual, error, score = self.row_data(key)
        values = (Path(key).name, pred or 'Failed', actual, '' if error is None else error, '' if score is None else f'{score:.1f}')
        if self.table.exists(key):
            self.table.item(key, values=values)
        else:
            self.table.insert('', 'end', iid=key, values=values)

    def update_summary(self):
        errors = [row[2] for key in self.results if (row := self.row_data(key))[2] is not None]
        stats = summarize(errors)
        failed = sum(r is None for r in self.results.values())
        fallback = sum(r is not None and r.reading is None for r in self.results.values())
        head = f'Images: {len(self.results)}  |  Failed: {failed}  |  Fallback: {fallback}  |  Missing: {self.missing}'
        if not stats:
            self.summary.configure(text=head+'\nNo labelled images evaluated.')
            return
        n = stats['count']
        self.summary.configure(text=head+f'\nLabelled predictions: {n}   |   Score: {stats["score"]:.1%}\n'
                               f'Exact: {stats["exact"]}/{n}   |   Within 2 min: {stats["within_2"]}/{n}\n'
                               f'Within 10 min: {stats["within_10"]}/{n}   |   Within 30 min: {stats["within_30"]}/{n}\n'
                               f'Over 30 min: {stats["over_30"]}/{n}   |   Mean error: {stats["mean_error"]:.1f} min')

    def select(self, event=None):
        selection = self.table.selection()
        if not selection:
            return
        self.active = selection[0]
        result = self.results[self.active]
        self.actual.delete(0, 'end')
        self.actual.insert(0, self.labels.get(self.active, ''))
        if result is None:
            self.prediction.configure(text='Failed')
            self.detail.configure(text=self.errors.get(self.active, 'Image could not be processed'))
        else:
            self.prediction.configure(text=result.prediction)
            clock = result.clock
            text = (f'{result.status}  |  {result.elapsed_ms:.0f} ms\n'
                    f'Face: {clock.method}  |  Face evidence: {clock.confidence:.2f}\n'
                    f'Radius: {clock.source_radius_px:.1f} px  |  Candidates: {len(result.candidates)}')
            if result.reading:
                h, m = result.reading.hour_hand, result.reading.minute_hand
                text += f'\nHour: {h.angle_deg:.1f}° / {h.length:.2f}R   |   Minute: {m.angle_deg:.1f}° / {m.length:.2f}R'
            _, _, error, score = self.row_data(self.active)
            if error is not None:
                text += f'\nError: {error} min  |  Tolerance score: {score:.1f}/1'
            self.detail.configure(text=text)
        self.draw_preview()

    def draw_preview(self):
        self.preview_job = None
        if not self.active:
            return
        index = self.tabs.index(self.tabs.select())
        label = self.previews[index]
        result = self.results[self.active]
        if result is None:
            label.configure(image='', text='No preview')
            return
        if index == 0:
            image = result.hand_overlay()
        elif index == 1:
            image = result.display_original if hasattr(result, 'display_original') else result.original_overlay()
        else:
            image = cv2.cvtColor(result.clock.edges, cv2.COLOR_GRAY2BGR)
        h, w = image.shape[:2]
        scale = min(max(100, self.tabs.winfo_width()-20)/w, max(100,self.tabs.winfo_height()-45)/h, 1.5)
        rgb = cv2.cvtColor(cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        ppm = f'P6\n{width} {height}\n255\n'.encode() + rgb.tobytes()
        photo = tk.PhotoImage(data=ppm, format='PPM')
        label.configure(image=photo, text='')
        label.image = photo

    def set_actual(self):
        if not self.active:
            return
        value = self.actual.get().strip()
        try:
            if value:
                time_minutes(value)
                self.labels[self.active] = value
            else:
                self.labels.pop(self.active, None)
            self.update_row(self.active)
            self.update_summary()
            self.select()
        except ValueError as error:
            messagebox.showerror('Actual time', str(error))

    def export(self):
        if not self.results:
            return
        filename = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')], initialfile='results.csv')
        if not filename:
            return
        with open(filename, 'w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image','path','predicted','actual','error_min','score','status','face_found','face_evidence','candidates','elapsed_ms'])
            for key, result in self.results.items():
                pred, actual, error, score = self.row_data(key)
                extra = [result.status,result.clock.found,round(result.clock.confidence,3),len(result.candidates),round(result.elapsed_ms,1)] if result else [self.errors.get(key,'Failed'),'','','','']
                writer.writerow([Path(key).name,key,pred,actual,error,score,*extra])
        messagebox.showinfo('Export', 'Results saved.')

    def clear(self):
        self.table.delete(*self.table.get_children())
        self.results.clear()
        self.labels.clear()
        self.errors.clear()
        self.active = None
        self.missing = 0
        self.submission_jobs = []
        self.prediction.configure(text='--:--')
        self.detail.configure(text='No image selected')
        self.actual.delete(0,'end')
        for label in self.previews:
            label.configure(image='',text='')
            label.image = None
        self.update_summary()
        self.progress.configure(text='Select an image to begin')


def main():
    cv2.setNumThreads(1)
    root = tk.Tk()
    ClockReaderApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()

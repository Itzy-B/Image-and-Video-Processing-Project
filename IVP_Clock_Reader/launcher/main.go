package main
import (
 "fmt"
 "os"
 "os/exec"
 "path/filepath"
 "bufio"
)
func run(name string,args ...string) error { c:=exec.Command(name,args...); c.Stdout=os.Stdout;c.Stderr=os.Stderr;c.Stdin=os.Stdin;return c.Run() }
func pause(err error){fmt.Println("\n",err,"\nPress Enter to close.");bufio.NewReader(os.Stdin).ReadString('\n')}
func main(){
 exe,e:=os.Executable();if e!=nil{pause(e);return}; dir:=filepath.Dir(exe);if e=os.Chdir(dir);e!=nil{pause(e);return}
 py:=filepath.Join(dir,".venv","Scripts","python.exe")
 if _,e=os.Stat(py);e!=nil {
  fmt.Println("Setting up Clock Reader...")
  if _,e=exec.LookPath("py.exe");e==nil{e=run("py.exe","-3","-m","venv",".venv")}else if _,e=exec.LookPath("python.exe");e==nil{e=run("python.exe","-m","venv",".venv")}else{pause(fmt.Errorf("Install Python 3.10 or newer from https://www.python.org/downloads/windows/ and enable Add Python to PATH, then launch again"));return}
  if e!=nil{pause(e);return}
 }
 if e=run(py,"-c","import cv2, numpy, tkinter");e!=nil {fmt.Println("Installing dependencies (internet required on first launch)...");if e=run(py,"-m","pip","install","-r","requirements.txt");e!=nil{pause(e);return}}
 if e=run(py,"launch.py");e!=nil{pause(e)}
}

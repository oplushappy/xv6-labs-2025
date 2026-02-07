#include "kernel/types.h"
#include "kernel/fcntl.h"
#include "user/user.h"
#include "kernel/riscv.h"

int
main(int argc, char *argv[])
{
  // Your code here.
  char *pre_word = "This may help.";
  int pre_len = 14; 
  
  uint64 total_pages = 16;
  uint64 total_size = total_pages * 4096;
  char *brk = sbrk(total_size);

  if (brk == (void*)-1) {
    exit(1);
  }

  for (uint64 i = 0; i < total_size - 64; i++) {
    
    if (brk[i] == 'T') {
      
      if (memcmp(&brk[i], pre_word, pre_len) == 0) {
        printf("%s\n", &brk[i + 16]);

        exit(0);
      }
    }
  }


  exit(1);
}

// Host-only: the PCIe link walk over a fake sysfs tree shaped like a B70 box (GPU -> the card's internal switch port at
// 2.5 GT/s x1 -> the switch's upstream port -> the root port), and the refusal text it picks.
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "check.h"
#include "cli/pcie_link.h"

namespace fs = std::filesystem;

namespace {

void put(const fs::path& p, const std::string& text) {
  std::ofstream(p) << text << "\n";
}

// root port -> switch upstream -> internal downstream -> GPU, as /sys/class/drm/<card>/device points at it
void add_card(const fs::path& sys, const std::string& card, const std::string& root_bdf, const std::string& up_bdf,
              const std::string& down_bdf, const std::string& gpu_bdf, const std::string& root_gts,
              const std::string& up_gts) {
  const fs::path base = sys / "devices" / "pci0000:00";
  const fs::path root = base / root_bdf, up = root / up_bdf, down = up / down_bdf, gpu = down / gpu_bdf;
  fs::create_directories(gpu);
  put(root / "current_link_speed", root_gts + " PCIe");
  put(root / "current_link_width", "16");
  put(up / "current_link_speed", up_gts + " PCIe");
  put(up / "current_link_width", "16");
  put(down / "current_link_speed", "2.5 GT/s PCIe");
  put(down / "current_link_width", "1");
  put(gpu / "current_link_speed", "2.5 GT/s PCIe");
  put(gpu / "current_link_width", "1");
  put(gpu / "vendor", "0x8086");
  fs::create_directories(sys / "class" / "drm" / card);
  fs::create_directory_symlink(gpu, sys / "class" / "drm" / card / "device");
}

}  // namespace

int main() {
  const fs::path sys = fs::temp_directory_path() / ("pcie_link_test_" + std::to_string(::getpid()));
  fs::remove_all(sys);
  add_card(sys, "card0", "0000:00:02.0", "0000:03:00.0", "0000:04:01.0", "0000:05:00.0", "8.0 GT/s", "8.0 GT/s");
  add_card(sys, "card1", "0000:00:03.0", "0000:06:00.0", "0000:07:01.0", "0000:08:00.0", "8.0 GT/s", "8.0 GT/s");
  CHECK_EQ(*cli::upstream_link_gts(sys, "card0"), 8.0);   // not the internal 2.5 x1
  CHECK_EQ(*cli::slowest_card_link_gts(sys), 8.0);
  // a slower root port is the slot's link
  add_card(sys, "card2", "0000:00:04.0", "0000:09:00.0", "0000:0a:01.0", "0000:0b:00.0", "5.0 GT/s", "16.0 GT/s");
  CHECK_EQ(*cli::upstream_link_gts(sys, "card2"), 5.0);
  CHECK_EQ(*cli::slowest_card_link_gts(sys), 5.0);
  CHECK(!cli::upstream_link_gts(sys, "card9").has_value());   // no such card
  CHECK(!cli::slowest_card_link_gts(sys / "nothing").has_value());   // no sysfs
  const std::string gen3 = cli::tp_four_cards_message(8.0), other = cli::tp_four_cards_message(16.0);
  CHECK(gen3.find("PCIe 3.0") != std::string::npos);
  CHECK_EQ(other, std::string("tp across four cards is not supported; use --parallel replica-tp or replica-pp"));
  CHECK_EQ(cli::tp_four_cards_message(std::nullopt), other);
  fs::remove_all(sys);
  std::printf("pcie_link_test: passed\n");
  return 0;
}
